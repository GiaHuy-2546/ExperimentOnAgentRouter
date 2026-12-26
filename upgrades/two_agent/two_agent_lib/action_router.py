# -*- coding: utf-8 -*-
"""
Router over actions: after every answer, choose what to do next within four LLM calls.

  stop      give the answer the scorer prefers
  ask       one more agent answers on its own (1 call)
  exchange  two agents that differ see each other's answer and keep or change their own (2 calls)
  kg        same with evidence sentences found by the KG: one agent reviews its own answer (1 call), or two agents that
            differ exchange answers and evidence (2 calls)

WHICH ACTION is learned and may read the KG (`KGSensor`). WHICH AGENT to ask never reads the KG: it is a fixed ranking
learned on the training questions, with the LLMs and prompts that were not used yet first.

A state is a path of steps, for example "Aa" = first answer, then asked a second agent:
  A first answer, a ask, x exchange, k KG evidence.
Every question can be replayed on every path from saved answers, so the value of an action is observed, not guessed.
"""
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from agentrouter_train.answer_scorer import _question_kind, candidate_features
from .debate_config import answers_agree
from .kg_diagnostics import ADJACENT, APART, COMPETING, KGSensor, NONE, SAME
from agentrouter_train.routing_utils import parse_backbone_role

STOP, ASK, EXCHANGE, KG = range(4)
ACTIONS = ("stop", "ask", "exchange", "kg")
STEP = {ASK: "a", EXCHANGE: "x", KG: "k"}
MAX_CALLS = 4
# Paths on which there is still a choice, deepest first: the order in which their classifiers are learned.
OPEN_PATHS = ("Aaa", "Aka", "Aa", "Ak", "A")
PATHS = ("A", "Ak", "Aka", "Akaa", "Aa", "Aax", "Aak", "Aaa", "Aaaa")


def path_calls(path: str) -> int:
    """Calls spent. The exchange, with or without evidence, comes after two answers and makes both agents write again."""
    return len(path) + (path in ("Aax", "Aak"))


def action_cost(path: str, action: int) -> int:
    return 0 if action == STOP else path_calls(path + STEP[action]) - path_calls(path)


# --------------------------------------------------------------------------------------------------
# Which agent
# --------------------------------------------------------------------------------------------------
def rank_agents(train_f1: np.ndarray, agents: Sequence[str], first: str, partner: Optional[str] = None) -> List[str]:
    """
    Order in which agents are asked. `train_f1` is [training questions, agents].

    Next is always the agent with the best mean F1 among those that repeat the least: a new LLM before a new prompt,
    a new prompt before a used one. `partner` fixes the second agent, because the exchange was only run
    between locked pairs.
    """
    mean = dict(zip(agents, np.asarray(train_f1, float).mean(0)))
    order = [first] + ([partner] if partner else [])
    while len(order) < len(agents):
        used_llm = {parse_backbone_role(a)[0] for a in order}
        used_set = {parse_backbone_role(a)[1] for a in order}

        def key(a):
            llm, setting = parse_backbone_role(a)
            return (llm not in used_llm, setting not in used_set if llm in used_llm else False, mean[a])

        order.append(max((a for a in agents if a not in order), key=key))
    return order


# --------------------------------------------------------------------------------------------------
# Questions and states
# --------------------------------------------------------------------------------------------------
@dataclass
class Item:
    """One question with the answers known so far. Round-2 answers are None when that action was never run."""
    qid: str
    task: str
    question: str
    context: str
    sensor: KGSensor
    first_answers: Dict[str, str]                                 # agent id -> answer of round 1
    review: Optional[str] = None                                  # first agent, own answer reviewed with KG evidence
    exchange: Optional[Tuple[str, str]] = None                    # (first agent, partner) after the plain exchange
    kg_exchange: Optional[Tuple[str, str]] = None                 # same with KG evidence
    memo: dict = field(default_factory=dict, repr=False)

    def held(self, path: str, order: Sequence[str]) -> Dict[str, str]:
        """Answers in hand at the end of `path`, by agent."""
        if path in ("Aax", "Aak"):
            pair = self.exchange if path == "Aax" else self.kg_exchange
            return dict(zip(order[:2], pair))
        out = {a: self.first_answers[a] for a in order[:path.count("a") + 1]}
        if path.startswith("Ak"):
            out[order[0]] = self.review
        return out


@dataclass(frozen=True)
class Actions:
    """What the router may do on a dataset. The exchange needs saved (or runnable) answers of the locked pair."""
    review: bool = True
    exchange: bool = True
    kg_exchange: bool = True
    max_calls: int = MAX_CALLS

    def allowed(self, item: Item, path: str, order: Sequence[str], gate: bool) -> List[int]:
        """`gate`: block KG evidence when the KG is torn. Off for the router that must not see the KG."""
        out, kg_ok = [STOP], item.sensor.usable or not gate
        if path not in OPEN_PATHS:
            return out
        out.append(ASK)
        if path == "A" and self.review and kg_ok:
            out.append(KG)
        if path == "Aa" and (self.exchange or self.kg_exchange):
            a, b = (item.first_answers[x] for x in order[:2])
            if not answers_agree(a, b, item.task, item.question):
                out += [EXCHANGE] * self.exchange + [KG] * (self.kg_exchange and kg_ok)
        return [x for x in out if path_calls(path) + action_cost(path, x) <= self.max_calls]


class StateReader:
    """Turns a state into features. The answer scorer is the only learned part."""

    def __init__(self, agents: Sequence[str]):
        self.agents = list(agents)

    def candidates(self, item: Item, path: str, order: Sequence[str]):
        held = item.held(path, order)
        key = ("cand", path in ("Aax", "Aak"), "k" in path, tuple(sorted(held.items())))
        if key not in item.memo:
            rows, cand = candidate_features(item.question, item.context, [held.get(a, "") for a in self.agents], self.agents)
            if len(cand):
                extra = np.tile([len(held), float(key[1]), float(key[2])], (len(cand), 1))
                rows = np.hstack([rows, extra])
            item.memo[key] = (rows, cand)
        return item.memo[key]

    def fit_scorer(self, items, golds, order, paths, seed: int):
        from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor

        from agentrouter_train.text_utils import f1_score
        X, y = [], []
        for item, gold in zip(items, golds):
            for p in paths(item):
                rows, cand = self.candidates(item, p, order)
                if len(cand):
                    X.append(rows)
                    y += [f1_score(c, gold) for c in cand]
        X, y = np.vstack(X), np.array(y)
        trees = ExtraTreesRegressor(100, min_samples_leaf=20, max_features=0.5, random_state=seed, n_jobs=2).fit(X, y)
        trees.n_jobs = 1                                          # many small predictions: starting threads costs more
        return [
            trees,
            HistGradientBoostingRegressor(max_iter=60, learning_rate=0.07, max_leaf_nodes=8, min_samples_leaf=60,
                                          l2_regularization=5.0, random_state=seed).fit(X, y),
        ]

    def read(self, scorer, items: Sequence[Item], path: str, order: Sequence[str]):
        """(answer to give now, flat features, KG features) of every item."""
        data = [self.candidates(it, path, order) for it in items]
        full = [d[0] for d in data if len(d[1])]
        pred = sum(m.predict(np.vstack(full)) for m in scorer) / len(scorer) if full else np.zeros(0)
        width = full[0].shape[1] if full else 0
        picks, flat, kg, at = [], [], [], 0
        for it, (rows, cand) in zip(items, data):
            s = pred[at:at + len(cand)]
            at += len(cand)
            rank = np.argsort(-s, kind="stable")
            ranked = [cand[i] for i in rank]
            second = s[rank[1]] if len(cand) > 1 else 0.0
            q = [len(it.context), len(it.question.split()), _question_kind(it.question)]
            if len(cand):
                flat.append([len(cand), s[rank[0]], second, s[rank[0]] - second, *q, *rows[rank[0]]])
            else:
                flat.append([0, 0, 0, 0, *q, *[0.0] * width])
            picks.append(ranked[0] if ranked else "")
            mk = ("kg", tuple(ranked[:2]))
            if mk not in it.memo:
                it.memo[mk] = it.sensor.features(ranked)
            kg.append(it.memo[mk])
        return picks, np.array(flat, float), np.array(kg, float)


# --------------------------------------------------------------------------------------------------
# Which action
# --------------------------------------------------------------------------------------------------
class ActionClassifier:
    """
    Classifier over actions, trained so that its most likely class is the action with the best expected utility.

    Labelling each question with its best action would be wrong: a large rare gain would count as much as a tiny common
    one. Every allowed action is a training row instead, weighted by how much better it is than the worst allowed one.
    The class probabilities are then proportional to that expected advantage.
    """

    def __init__(self, model: str = "lgbm", seed: int = 0):
        if model not in ("lgbm", "logreg"):
            raise ValueError(f"unknown model: {model}")
        self.model, self.seed, self.clf, self.classes = model, seed, None, np.array([STOP])

    def fit(self, X: np.ndarray, utility: np.ndarray) -> "ActionClassifier":
        """`utility` is [questions, actions], NaN where an action is not allowed."""
        gain = np.nan_to_num(utility - np.nanmin(utility, 1, keepdims=True), nan=0.0)
        row, label = np.where(gain > 1e-9)
        self.classes = np.unique(label) if len(label) else np.array([STOP])
        if len(self.classes) < 2:
            return self
        w = gain[row, label]
        w = w / w.mean()
        if self.model == "lgbm":
            from lightgbm import LGBMClassifier
            self.clf = LGBMClassifier(n_estimators=60, learning_rate=0.05, num_leaves=7, min_child_samples=40, reg_lambda=10.0,
                                      random_state=self.seed, n_jobs=2, deterministic=True, force_col_wise=True, verbose=-1)
            self.clf.fit(X[row], label, sample_weight=w)
        else:
            from sklearn.linear_model import LogisticRegression
            from sklearn.pipeline import make_pipeline
            from sklearn.preprocessing import StandardScaler
            self.clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=2000))
            self.clf.fit(X[row], label, logisticregression__sample_weight=w)
        return self

    def choose(self, X: np.ndarray, allowed: Sequence[Sequence[int]]) -> np.ndarray:
        p = np.zeros((len(X), len(ACTIONS)))
        if self.clf is None:
            p[:, self.classes[0]] = 1.0
        elif len(X):
            p[:, self.classes] = self.clf.predict_proba(X)
        mask = np.zeros_like(p, bool)
        for i, acts in enumerate(allowed):
            mask[i, list(acts)] = True
        return np.where(mask, p, -1.0).argmax(1)                  # a tie goes to the cheaper action


FEATURE_SETS = ("flat", "kg", "kg_shuffled")


class ActionRouter:
    """
    `features`: "flat" never sees the KG, "kg" adds the KG signals, "kg_shuffled" adds the signals of other questions.
    The last one is the control: a gain it shares with "kg" does not come from the KG.
    """

    def __init__(self, reader: StateReader, order: Sequence[str], actions: Actions, features: str = "kg",
                 price: float = 0.01, model: str = "lgbm", seed: int = 0):
        if features not in FEATURE_SETS:
            raise ValueError(f"unknown features: {features}")
        self.reader, self.order, self.actions = reader, list(order), actions
        self.features, self.price, self.model, self.seed = features, price, model, seed
        self.scorer, self.clf = None, {}

    @property
    def gate(self) -> bool:
        return self.features == "kg"

    def _matrix(self, flat, kg, path):
        if self.features == "flat":
            return flat
        if self.features == "kg_shuffled":
            kg = kg[np.random.default_rng([self.seed, PATHS.index(path), len(kg)]).permutation(len(kg))]
        return np.hstack([flat, kg])

    def fit(self, table: "TrainTable", scorer) -> "ActionRouter":
        """Backward induction: what an action is worth depends on how well the router continues after it."""
        self.scorer, n = scorer, len(table.items)
        value = {p: table.value[p].copy() for p in PATHS}
        for path in OPEN_PATHS:
            acts = [self.actions.allowed(it, path, self.order, self.gate) for it in table.items]
            U = np.full((n, len(ACTIONS)), np.nan)
            U[:, STOP] = table.value[path]
            for a in (ASK, EXCHANGE, KG):
                ok = np.array([a in x for x in acts])
                if ok.any():
                    U[ok, a] = value[path + STEP[a]][ok] - self.price * action_cost(path, a)
            X = self._matrix(table.flat[path], table.kg[path], path)
            use = ~np.isnan(X).any(1)                             # "Ak..." does not exist where the review was never run
            pick = np.zeros(n, int)
            for h in (0, 1):                                      # choices valued on questions the classifier has not seen
                tr, te = use & (table.half != h), use & (table.half == h)
                if tr.any() and te.any():
                    m = ActionClassifier(self.model, self.seed).fit(X[tr], U[tr])
                    pick[te] = m.choose(X[te], [acts[i] for i in np.where(te)[0]])
            value[path] = U[np.arange(n), pick]
            if use.any():
                self.clf[path] = ActionClassifier(self.model, self.seed).fit(X[use], U[use])
        return self

    def decide(self, items: Sequence[Item], path: str):
        """(action, answer to give if it stops) for items that are all at `path`."""
        picks, flat, kg = self.reader.read(self.scorer, items, path, self.order)
        acts = [self.actions.allowed(it, path, self.order, self.gate) for it in items]
        if path not in self.clf:
            return np.zeros(len(items), int), picks
        return self.clf[path].choose(self._matrix(flat, kg, path), acts), picks


class RulePolicy:
    """
    Fixed rules on the same states, as baselines. `rule(item, path, geometry, allowed) -> action`.
    `kg_rule` below writes down the intuition behind the KG signals, without any learning.
    """

    def __init__(self, reader, order, actions, scorer, rule: Callable, gate: bool = False):
        self.reader, self.order, self.actions, self.scorer, self.rule, self.gate = reader, list(order), actions, scorer, rule, gate

    def decide(self, items, path):
        cand = [self.reader.candidates(it, path, self.order)[1] for it in items]
        picks, _, _ = self.reader.read(self.scorer, items, path, self.order)
        out = []
        for it, c in zip(items, cand):
            acts = self.actions.allowed(it, path, self.order, self.gate)
            geo = it.sensor.geometry(c[0], c[1]) if len(c) > 1 else NONE
            a = self.rule(it, path, geo, acts)
            out.append(a if a in acts else STOP)
        return np.array(out, int), picks


def kg_rule(item: Item, path: str, geometry: str, allowed: Sequence[int]) -> int:
    if path == "A":
        return ASK
    if path != "Aa" or geometry in (NONE, SAME):
        return STOP if geometry in (NONE, SAME) else ASK if path == "Aaa" else STOP
    if geometry in (COMPETING, ADJACENT, APART):                  # two real candidates: let them argue, with evidence if possible
        return next((a for a in (KG, EXCHANGE) if a in allowed), ASK)
    return ASK                                                    # an answer outside the KG, or yes/no: get another opinion


def after_two(action: int) -> Callable:
    """Always ask two agents. If they differ: stop, ask two more, or exchange."""
    def rule(item, path, geometry, allowed):
        if path == "A":
            return ASK
        if path == "Aa" and geometry != NONE:
            return action
        return ASK if path == "Aaa" and action == ASK else STOP
    return rule


def always(first: int) -> Callable:
    return lambda item, path, geometry, allowed: first if path == "A" else STOP


# --------------------------------------------------------------------------------------------------
# Running a policy
# --------------------------------------------------------------------------------------------------
def run_policy(policy, items: Sequence[Item], execute: Optional[Callable] = None):
    """
    Answer every question. Questions move in waves, so all calls of a wave can go to the GPU as one batch.

    `execute(requests)` must fill in the answers that the requested steps need; each request is (item, action, path,
    agents that write). None replays saved answers. Returns (answers, calls, paths).
    """
    n = len(items)
    if execute is not None:
        execute([(it, ASK, "", policy.order[:1]) for it in items])
    paths, answers, live = ["A"] * n, [""] * n, list(range(n))
    while live:
        requests, going = [], []
        for path in sorted({paths[i] for i in live}):
            idx = [i for i in live if paths[i] == path]
            acts, picks = policy.decide([items[i] for i in idx], path)
            for i, a, pick in zip(idx, acts, picks):
                if a == STOP:
                    answers[i] = pick
                    continue
                who = [policy.order[path.count("a") + 1]] if a == ASK else policy.order[:action_cost(path, a)]
                requests.append((items[i], int(a), path, who))
                paths[i] = path + STEP[int(a)]
                going.append(i)
        if execute is not None and requests:
            execute(requests)
        live = sorted(going)
    return answers, np.array([path_calls(p) for p in paths]), paths


# --------------------------------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------------------------------
@dataclass
class TrainTable:
    items: List[Item]
    value: Dict[str, np.ndarray]                                  # F1 if the router stops at the path, NaN if not observed
    flat: Dict[str, np.ndarray]
    kg: Dict[str, np.ndarray]
    half: np.ndarray


def observed_paths(item: Item, order: Sequence[str], actions: Actions) -> List[str]:
    """Paths of `item` that saved answers cover."""
    out = ["A", "Aa", "Aaa", "Aaaa"]
    if actions.review:
        out += ["Ak", "Aka", "Akaa"]
    legal = actions.allowed(item, "Aa", order, gate=False)
    return out + ["Aax"] * (EXCHANGE in legal) + ["Aak"] * (KG in legal)


def build_table(reader: StateReader, items, golds, groups, folds, order, actions, seed: int) -> TrainTable:
    """States of the training questions, read by scorers that never saw their passage."""
    from agentrouter_train.text_utils import f1_score
    n, value, flat, kg = len(items), {}, {}, {}
    folds, cover = np.asarray(folds), [set(observed_paths(it, order, actions)) for it in items]
    paths_of = {id(it): sorted(c) for it, c in zip(items, cover)}
    for k in sorted(set(folds.tolist())):
        tr = np.where(folds != k)[0]
        scorer = reader.fit_scorer([items[i] for i in tr], [golds[i] for i in tr], order, lambda it: paths_of[id(it)], seed)
        for path in PATHS:
            te = [i for i in np.where(folds == k)[0] if path in cover[i]]
            if not te:
                continue
            picks, f, g = reader.read(scorer, [items[i] for i in te], path, order)
            if path not in value:
                value[path] = np.full(n, np.nan)
                flat[path], kg[path] = np.full((n, f.shape[1]), np.nan), np.full((n, g.shape[1]), np.nan)
            value[path][te] = [f1_score(p, golds[i]) for p, i in zip(picks, te)]
            flat[path][te], kg[path][te] = f, g
    for path in PATHS:                                            # never observed on this dataset
        value.setdefault(path, np.full(n, np.nan))
        flat.setdefault(path, np.full((n, 1), np.nan))
        kg.setdefault(path, np.full((n, 1), np.nan))
    names = sorted(set(groups))
    side = dict(zip(names, np.random.default_rng([seed, 7]).integers(0, 2, len(names))))
    return TrainTable(list(items), value, flat, kg, np.array([side[g] for g in groups]))


def fit_final_scorer(reader, items, golds, order, actions, seed: int):
    return reader.fit_scorer(items, golds, order, lambda it: observed_paths(it, order, actions), seed)
