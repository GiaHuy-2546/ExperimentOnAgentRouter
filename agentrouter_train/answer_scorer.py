# -*- coding: utf-8 -*-
"""
Answer scorer: choose among the answers the agents gave, instead of choosing among agents.

A small regressor predicts the F1 of every distinct answer from cheap signals: how many agents and LLMs gave it, its
form, where it appears in the passage, and how close its paragraph is to the question in the paragraph graph.
It makes no LLM call and is trained on the training folds only.
"""
import re
from collections import defaultdict
from functools import lru_cache
from typing import Dict, List, Sequence

import numpy as np

from .evidence import _base_title, rank_paragraphs, split_paragraphs
from .routing_utils import INVALID_VOTE_ANSWERS, parse_backbone_role
from .text_utils import canon_for_match, f1_score, normalize_space

_STOP = set(
    "the a an of in on at to for and or is was were are be been by with from that this which who whom whose what when where how "
    "did does do has had have it its as his her their he she they "
    "là của và có được trong ở cho với các những một này đó khi nào ai gì đâu bao nhiêu không phải đã bị thì mà về".split()
)
_QUESTION_WORDS = ["how many", "how much", "bao nhiêu", "mấy", "who", "ai ", "when", "what year", "khi nào", "năm nào", "ngày nào",
                   "where", "ở đâu", "which", "nào", "why", "vì sao", "tại sao", "what", "gì", "how"]


def _question_kind(q: str) -> int:
    q = q.lower()
    return next((i for i, w in enumerate(_QUESTION_WORDS) if w in q), len(_QUESTION_WORDS))


@lru_cache(maxsize=2048)
def _read_passage(question: str, context: str):
    """What does not depend on the answers. The same question is scored again for every set of answers."""
    text = canon_for_match(context)
    sents = [canon_for_match(s) for s in re.split(r"(?<=[.!?])\s+", normalize_space(context))]
    tokens = [set(s.split()) for s in sents]
    q_all = set(canon_for_match(question).split())
    q_words = q_all - _STOP
    titles, paras = split_paragraphs(context)
    order = rank_paragraphs(question, titles, paras)["graph"]
    place = {p: r for r, p in enumerate(order)}
    paras_c = [canon_for_match(p) for p in paras]
    titles_c = [canon_for_match(_base_title(t)) for t in titles]
    return text, sents, tokens, q_all, q_words, paras, place, paras_c, titles_c


def candidate_features(question: str, context: str, answers: Sequence[str], agents: Sequence[str]):
    """Returns (feature rows, candidate answers). Empty when no agent gave a usable answer."""
    llms = sorted({parse_backbone_role(a)[0] for a in agents})
    settings = sorted({parse_backbone_role(a)[1] for a in agents})
    who: Dict[str, List[int]] = defaultdict(list)
    raw: Dict[str, str] = {}
    for j, a in enumerate(answers):
        key = canon_for_match(a)
        if key not in INVALID_VOTE_ANSWERS:
            who[key].append(j)
            raw.setdefault(key, a)
    if not who:
        return np.zeros((0, 0)), []

    text, sents, tokens, q_all, q_words, paras, place, paras_c, titles_c = _read_passage(question, context)
    total = sum(map(len, who.values()))
    top = max(map(len, who.values()))

    rows = []
    for key, votes in who.items():
        words = set(key.split())
        by_llm = [sum(parse_backbone_role(agents[j])[0] == m for j in votes) for m in llms]
        by_set = [sum(parse_backbone_role(agents[j])[1] == s for j in votes) for s in settings]
        hit = [i for i, s in enumerate(sents) if key in s]

        def near(i):
            return tokens[i] | (tokens[i - 1] if i else set()) | (tokens[i + 1] if i + 1 < len(tokens) else set())

        where = [place[i] for i, p in enumerate(paras_c) if key in p]
        rows.append([
            len(votes) / total, *by_llm, *by_set, sum(x > 0 for x in by_llm),
            sum(len(o) * f1_score(key, k) for k, o in who.items()) / total, len(who), top / total,
            len(words), len(key), float(any(c.isdigit() for c in key)), float(key in ("yes", "no", "đúng", "không")),
            _question_kind(question), float(raw[key][:1].isupper()), len(words & q_all) / max(len(words), 1),
            float(any(key != k and key in k for k in who)), float(any(key != k and k in key for k in who)), len(question.split()),
            float(bool(hit)), np.log1p(text.count(key)),
            max((len(q_words & tokens[i]) for i in hit), default=0) / max(len(q_words), 1),
            max((len(q_words & near(i)) for i in hit), default=0) / max(len(q_words), 1),
            min(where, default=len(paras)), sum(x < 3 for x in where), float(any(key == t for t in titles_c if t)),
        ])
    return np.array(rows, float), [raw[k] for k in who]


def cross_validated_answers(questions: Sequence[dict], answers: Sequence[Sequence[str]], agents: Sequence[str],
                            folds: np.ndarray, seeds: int = 3) -> List[List[str]]:
    """For every seed, the answer chosen for every question by a scorer that never saw its passage."""
    from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor

    data = [candidate_features(q["question"], q["context"], a, agents) for q, a in zip(questions, answers)]
    target = [np.array([f1_score(c, q["gold"]) for c in cand]) for q, (_, cand) in zip(questions, data)]
    out = []
    for seed in range(seeds):
        chosen = [""] * len(questions)
        for k in sorted(set(folds.tolist())):
            tr = [i for i in range(len(data)) if folds[i] != k and data[i][1]]
            te = [i for i in range(len(data)) if folds[i] == k and data[i][1]]
            if not tr or not te:
                continue
            X, y = np.vstack([data[i][0] for i in tr]), np.concatenate([target[i] for i in tr])
            models = [
                ExtraTreesRegressor(100, min_samples_leaf=5, max_features=0.5, random_state=seed, n_jobs=-1).fit(X, y),
                HistGradientBoostingRegressor(max_iter=60, learning_rate=0.07, max_leaf_nodes=8, min_samples_leaf=25,
                                              l2_regularization=5.0, random_state=seed).fit(X, y),
            ]
            pred = sum(m.predict(np.vstack([data[i][0] for i in te])) for m in models)
            at = 0
            for i in te:
                n = len(data[i][1])
                chosen[i] = data[i][1][int(pred[at:at + n].argmax())]
                at += n
        out.append(chosen)
    return out
