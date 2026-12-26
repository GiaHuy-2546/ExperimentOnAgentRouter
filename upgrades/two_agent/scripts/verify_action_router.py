# -*- coding: utf-8 -*-
"""
CPU checks of the router over actions, on synthetic questions. No data and no LLM needed, about ten seconds.

    python upgrades/two_agent/scripts/verify_action_router.py
"""
import os
import sys

import numpy as np

HERE = os.path.abspath(os.path.dirname(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", "improved"))
sys.path[:0] = [HERE, os.path.join(HERE, ".."), ROOT, os.path.join(ROOT, "scripts")]

import eval_action_router as ev
from two_agent_lib import action_router as ar
from two_agent_lib import kg_diagnostics as kd
from agentrouter_train.batch_prompts import agent_id
from two_agent_lib.debate_config import SINGLE_G_AGENT, VIEW

AG = ev.AGENTS
FIRST, PARTNER = agent_id("qwen2p5_3b", "reason"), agent_id("gemma2_2b", "raw")


def kg(nodes, pairs):
    return ([{"id": n, "type": "X", "mentions": 1} for n in nodes], [], [[a, "verb:x", b] for a, b in pairs])


def test_sensor():
    ctx = "Title: Alpha Film\nAlpha Film was made by Bob Stone.\n\nTitle: Bob Stone\nBob Stone was born in Ghent. Carl Reed lives in Oslo."
    s = kd.KGSensor("Where was the director of Alpha Film born?", ctx,
                    kg(["Alpha Film", "Bob Stone", "Ghent", "Carl Reed", "Oslo", "Lima"],
                       [("Alpha Film", "Bob Stone"), ("Bob Stone", "Ghent"), ("Alpha Film", "Lima"), ("Carl Reed", "Oslo")]))
    for a, b, want in (("Ghent", "Ghent.", kd.NONE), ("Bob Stone", "Bob Stone director", kd.SAME), ("Ghent", "Bob Stone", kd.ADJACENT),
                       ("Ghent", "Zurich", kd.ONE_OFF), ("Zurich", "Quito", kd.BOTH_OFF), ("Ghent", "Lima", kd.COMPETING),
                       ("Ghent", "Oslo", kd.APART), ("yes", "Ghent", kd.UNTYPED), ("", "Ghent", kd.UNTYPED), ("đúng", "không", kd.UNTYPED)):
        assert s.geometry(a, b) == s.geometry(b, a) == want, (a, b, s.geometry(a, b), want)
    d = s.diagnose(["Ghent"])
    assert d["answer_distance"] == 2 and d["answer_crosses_paragraphs"] == 1 and d["answer_link"] == 1, d
    assert s.diagnose(["Bob Stone"])["answer_crosses_paragraphs"] == 0
    assert s.diagnose(["Oslo"])["answer_distance"] == kd.FAR
    assert s.usable and len(s.features(["Ghent", "Lima"])) == len(kd.KG_FEATURE_NAMES)
    for torn in (None, kg([], []), kg(["Alpha Film", "Ghent"], []), kg(["Bob Stone", "Ghent"], [("Bob Stone", "Ghent")])):
        assert not kd.KGSensor("Where was the director of Alpha Film born?", ctx, torn).usable


def world(n=360, seed=0):
    """
    Only the KG tells the two kinds of question apart. On half of them the two answers sit on competing branches, the
    first answer is wrong and the exchange repairs it. On the others the answers are neighbours, the first is right and
    the exchange breaks it.
    """
    r, items, gold = np.random.default_rng(seed), [], []
    for i in range(n):
        q, a, b, c = (f"{w}{i}" for w in ("Film", "Aaa", "Bbb", "Ccc"))
        hard = r.random() < 0.5
        nodes = kg([q, a, b, c], [(q, a), (q, b)] if hard else [(q, a), (a, b)])
        ctx = f"{q} opened. {a} was there. {b} was there. {c} was there."
        answers = {x: str(r.choice([a, b, c])) for x in AG}
        answers.update({FIRST: a, PARTNER: b})
        after = (c, c) if hard else (b, b)
        items.append(ar.Item(f"q{i}", "hotpotqa", f"Who made {q}?", ctx, kd.KGSensor(f"Who made {q}?", ctx, nodes), answers,
                             review=a, exchange=after, kg_exchange=after))
        gold.append(c if hard else a)
    return items, gold


def test_actions_and_ranking():
    it = world(1)[0][0]
    assert [ar.path_calls(p) for p in ar.PATHS] == [1, 2, 3, 4, 2, 4, 4, 3, 4]
    order = [FIRST, PARTNER] + [a for a in AG if a not in (FIRST, PARTNER)]
    on = ar.Actions()
    assert on.allowed(it, "A", order, True) == [ar.STOP, ar.ASK, ar.KG]
    assert on.allowed(it, "Aa", order, True) == [ar.STOP, ar.ASK, ar.EXCHANGE, ar.KG]
    assert ar.Actions(max_calls=3).allowed(it, "Aa", order, True) == [ar.STOP, ar.ASK]
    assert ar.Actions(max_calls=2).allowed(it, "Aa", order, True) == [ar.STOP]
    assert on.allowed(it, "Aaaa", order, True) == on.allowed(it, "Aax", order, True) == [ar.STOP]
    torn = ar.Item("t", "hotpotqa", it.question, it.context, kd.KGSensor(it.question, it.context, None), dict(it.first_answers))
    assert ar.KG not in on.allowed(torn, "A", order, True) + on.allowed(torn, "Aa", order, True)
    assert ar.KG in on.allowed(torn, "A", order, False)
    torn.first_answers[PARTNER] = torn.first_answers[FIRST]
    assert on.allowed(torn, "Aa", order, False) == [ar.STOP, ar.ASK], "nothing to exchange when both agree"

    f1 = np.tile([0.5, 0.9, 0.8, 0.7, 0.3, 0.4, 0.2, 0.1], (3, 1))
    got = ar.rank_agents(f1, AG, FIRST)
    assert sorted(got) == sorted(AG) and got[0] == FIRST
    assert len({ar.parse_backbone_role(a)[0] for a in got[:4]}) == 4, "the first four agents must use four LLMs"
    assert got[1] == AG[2] and ar.rank_agents(f1, AG, FIRST, PARTNER)[1] == PARTNER


def test_classifier_weighs_gains():
    """Asking helps on 20% of the questions by 1.0 and costs 0.1 on the others: always ask, though stopping is right more often."""
    X, U = np.random.default_rng(0).random((400, 3)), np.full((400, 4), np.nan)
    U[:, ar.STOP], U[:, ar.ASK] = 0.0, -0.1
    U[::5, ar.ASK] = 1.0
    for model in ("lgbm", "logreg"):
        m = ar.ActionClassifier(model).fit(X, U)
        assert (m.choose(X, [[ar.STOP, ar.ASK]] * 400) == ar.ASK).mean() > 0.9, model
        assert (m.choose(X, [[ar.STOP]] * 400) == ar.STOP).all(), "a blocked action was chosen"
        assert (ar.ActionClassifier(model).fit(X, np.where(np.isnan(U), np.nan, 0.0)).choose(X, [[0, 1]] * 400) == ar.STOP).all()


def test_learns_from_kg_and_online_equals_replay():
    items, gold = world()
    groups = [it.qid for it in items]
    folds, cut = np.arange(len(items)) % 5, 240
    actions, reader = ar.Actions(), ar.StateReader(AG)
    order = [FIRST, PARTNER] + [a for a in AG if a not in (FIRST, PARTNER)][:2]
    table = ar.build_table(reader, items[:cut], gold[:cut], groups[:cut], folds[:cut], order, actions, 0)
    scorer = ar.fit_final_scorer(reader, items[:cut], gold[:cut], order, actions, 0)
    test, tg = items[cut:], gold[cut:]
    score = {}
    for model in ("lgbm", "logreg"):
        for feats in ar.FEATURE_SETS:
            router = ar.ActionRouter(reader, order, actions, feats, 0.01, model).fit(table, scorer)
            ans, calls, paths = ar.run_policy(router, test)
            assert max(calls) <= 4 and [ar.path_calls(p) for p in paths] == calls.tolist()
            score[feats] = np.mean([a == g for a, g in zip(ans, tg)])
        assert score["kg"] > 0.95 and score["kg"] > max(score["flat"], score["kg_shuffled"]) + 0.15, (model, score)

        # Online: answers appear only when the router asks for them. A peek at a missing one would raise.
        full = {it.qid: it for it in test}
        blank = [ar.Item(it.qid, it.task, it.question, it.context, it.sensor, {}) for it in test]
        router = ar.ActionRouter(reader, order, actions, "kg", 0.01, model).fit(table, scorer)
        spent = []

        def execute(requests):
            for it, action, path, who in requests:
                src = full[it.qid]
                spent.append(len(who))
                if action == ar.ASK:
                    it.first_answers[who[0]] = src.first_answers[who[0]]
                elif path == "A":
                    it.review = src.review
                else:
                    name = "exchange" if action == ar.EXCHANGE else "kg_exchange"
                    setattr(it, name, getattr(src, name))

        a1, c1, p1 = ar.run_policy(router, test)
        a2, c2, p2 = ar.run_policy(router, blank, execute)
        assert a1 == a2 and p1 == p2 and c1.tolist() == c2.tolist() and sum(spent) == c1.sum(), "online run differs from replay"


def test_labels_match_config():
    for task in VIEW:
        got = ev.locked_partner(task)
        assert (got is None) == (task == "newsqa"), task
        if got:
            pair = (ev.LOCKED_PAIRS if got[0] == "pair1" else ev.PAIR2)[task]
            assert pair[got[2]] == SINGLE_G_AGENT[task] and pair[1 - got[2]] == got[1]


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok ", name, flush=True)
