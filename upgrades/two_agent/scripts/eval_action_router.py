# -*- coding: utf-8 -*-
"""
Train and judge the router over actions on the validation set, by replaying saved answers. CPU only, no LLM call.

    python upgrades/two_agent/scripts/eval_action_router.py --data_dir <frozen validation data> --moi1_work <output folder of Mới 1> --out <folder>

Every number is out of fold: agent ranking, answer scorer and router never see the passage they are tested on.
Without `--moi1_work` the exchange and KG actions have no saved outcome. They are switched off and the report says so.

The question to answer is `kg - flat`: does the router do better when it reads the KG? It counts only if `kg` also beats
`kg_shuffled`, the same router reading the KG signals of other questions.

`--save_policy` also fits the router on the whole validation set, for the test run.
"""
import argparse
import glob
import os
import sys
import time

import numpy as np

HERE = os.path.abspath(os.path.dirname(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", "improved"))       # the shared code; its programs run from there
sys.path[:0] = [HERE, os.path.join(HERE, ".."), ROOT, os.path.join(ROOT, "scripts")]

from two_agent_lib.action_router import (
    ASK, EXCHANGE, FEATURE_SETS, KG, STOP, ActionRouter, Actions, Item, RulePolicy, StateReader, after_two, always,
    build_table, fit_final_scorer, kg_rule, rank_agents, run_policy,
)
from agentrouter_train.batch_prompts import BASE_LLMS, REASON, agent_id
from two_agent_lib.debate_config import LOCKED_PAIRS, ORDER, PAIR2, SINGLE_G_AGENT, VIEW, answers_agree, clean_answer
from two_agent_lib.kg_diagnostics import GEOMETRIES, KGSensor, NONE
from agentrouter_train.text_utils import exact_match, f1_score
from eval_moi1 import Answers, boot, fmt_ci, load_round2, locate_task_dirs, make_folds, read_json
from run_upgrade import TASKS, write_json

AGENTS = [agent_id(b, s) for b in BASE_LLMS for s in ("raw", REASON)]
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:6.0f}s] {msg}", flush=True)


def locked_partner(task):
    """(pair id, partner of the first agent, position of the first agent in the pair), or None: then nothing was exchanged."""
    first = SINGLE_G_AGENT[task]
    for pair_id, pairs in (("pair1", LOCKED_PAIRS), ("pair2", PAIR2)):
        if first in pairs.get(task, ()):
            at = pairs[task].index(first)
            return pair_id, pairs[task][1 - at], at
    return None


def load_task(task, task_dir, r2, limit=0):
    """Questions with every saved answer, and the actions whose outcome is known."""
    a, view = Answers(task_dir, task, TASKS[task]), VIEW[task]
    kg_path = os.path.join(task_dir, task, "extract.json")
    if not os.path.exists(kg_path):
        raise FileNotFoundError(f"{task}: no KG at {kg_path}")
    extract = read_json(kg_path)
    first, locked = agent_id(*SINGLE_G_AGENT[task]), locked_partner(task)
    pool = [(b, s) for b in BASE_LLMS for s in ("raw", REASON)]
    items = []
    for q in a.questions:
        rec = {agent_id(*p): a.record(view, *p, q) for p in pool}
        lost = [k for k, r in rec.items() if r is None]
        if lost:
            raise ValueError(f"{task} {q['qid']}: no saved answer of {lost}")
        items.append(Item(q["qid"], task, q["question"], q["context"], KGSensor(q["question"], q["context"], extract.get(q["qid"])),
                          {k: clean_answer(r["ans"], task, q["question"]) for k, r in rec.items()}))

    def got(pair_id, branch, idx, it):
        r = r2.get((task, pair_id, branch, idx, it.qid))
        if r is None:
            return None
        # Round 2 must have started from the answers replayed here.
        ag = agent_id(r["llm"], r["set"])
        if clean_answer(r["round1_ans"], task, it.question) != it.first_answers[ag] or r["view"] != view:
            raise ValueError(f"{task} {it.qid} {branch}: round 2 does not start from the saved round-1 answer")
        return clean_answer(r["ans"], task, it.question)

    def complete(name, need, values):
        have = sum(v is not None for v in values)
        if have not in (0, need):
            raise ValueError(f"{task}: {name} is only there for {have} of {need} questions, finish Mới 1 first")
        return need > 0 and have == need

    for it in items:
        it.review = got("single", "G", 0, it)
    known = {"review": complete("the KG review", len(items), [it.review for it in items]), "exchange": False, "kg_exchange": False}
    partner = None
    if locked:
        pair_id, other, at = locked
        partner = agent_id(*other)
        differ = [it for it in items if not answers_agree(it.first_answers[first], it.first_answers[partner], task, it.question)]
        for name, branch in (("exchange", "C"), ("kg_exchange", "E")):
            for it in differ:
                two = got(pair_id, branch, at, it), got(pair_id, branch, 1 - at, it)
                setattr(it, name, None if None in two else two)
            known[name] = complete(name, len(differ), [getattr(it, name) for it in differ])
    keep = slice(0, limit or None)
    return items[keep], a.gold[keep], a.groups[keep], first, partner, known


def rules(known):
    out = {"one agent": always(STOP), "ask 2": after_two(STOP), "ask 2, differ: ask 2 more": after_two(ASK)}
    if known["review"]:
        out["KG review"] = always(KG)
    if known["exchange"]:
        out["ask 2, differ: exchange"] = after_two(EXCHANGE)
    if known["kg_exchange"]:
        out["ask 2, differ: exchange + KG"] = after_two(KG)
    out["KG rules, not learned"] = kg_rule
    return out


def by_geometry(table, reader, order):
    """What each action is really worth on every kind of disagreement. Checks the intuition behind the KG signals."""
    kinds = []
    for it in table.items:
        c = reader.candidates(it, "Aa", order)[1]
        kinds.append(it.sensor.geometry(c[0], c[1]) if len(c) > 1 else NONE)
    kinds, out = np.array(kinds), {}
    for g in GEOMETRIES:
        i = kinds == g
        if i.any():
            out[g] = {"n": int(i.sum()), **{name: None if np.isnan(table.value[p][i]).all() else round(100 * float(np.nanmean(table.value[p][i])), 1)
                                            for name, p in (("stop", "Aa"), ("ask", "Aaaa"), ("exchange", "Aax"), ("kg", "Aak"))}}
    return out


def router_name(features, price):
    return f"router {features} @{price:g}"


def evaluate(task, task_dir, r2, a):
    items, gold, groups, first, partner, known = load_task(task, task_dir, r2, a.limit)
    folds, actions = make_folds(groups, 5), Actions(**known, max_calls=a.max_calls)
    n, reader = len(items), StateReader(AGENTS)
    F1 = np.array([[f1_score(it.first_answers[x], g) for x in AGENTS] for it, g in zip(items, gold)])
    log(f"{task}: {n} questions, known outcomes {known}, KG usable on {np.mean([it.sensor.usable for it in items]):.0%}")

    f1, em, calls, paths, orders = {}, {}, {}, {}, []

    def put(name, seed, te, answers, spent, path):
        for box, new in ((f1, [f1_score(x, gold[i]) for x, i in zip(answers, te)]),
                         (em, [exact_match(x, gold[i]) for x, i in zip(answers, te)]), (calls, spent)):
            box.setdefault(name, np.zeros((a.seeds, n)))[seed, te] = new
        paths.setdefault(name, np.empty((a.seeds, n), object))[seed, te] = path

    for k in range(5):
        tr, te = np.where(folds != k)[0], np.where(folds == k)[0]
        order = rank_agents(F1[tr], AGENTS, first, partner)
        orders.append(order[:a.max_calls])
        train = [items[i] for i in tr], [gold[i] for i in tr]
        test = [items[i] for i in te]
        for seed in range(a.seeds):
            table = build_table(reader, *train, [groups[i] for i in tr], folds[tr], order, actions, seed)
            scorer = fit_final_scorer(reader, *train, order, actions, seed)
            for name, rule in rules(known).items():
                put(name, seed, te, *run_policy(RulePolicy(reader, order, actions, scorer, rule, gate=rule is kg_rule), test))
            for price in a.prices:
                for feats in FEATURE_SETS:
                    r = ActionRouter(reader, order, actions, feats, price, a.model, seed).fit(table, scorer)
                    put(router_name(feats, price), seed, te, *run_policy(r, test))
        log(f"{task}: fold {k + 1}/5")

    f1, em, calls = ({x: v.mean(0) for x, v in d.items()} for d in (f1, em, calls))
    out = {"n": n, "known": known, "first": first, "partner": partner, "orders": orders, "policies": {}, "compare": {}}
    for x in f1:
        p, c = np.unique(paths[x].ravel().astype(str), return_counts=True)
        out["policies"][x] = {"f1": round(100 * f1[x].mean(), 2), "em": round(100 * em[x].mean(), 2),
                              "calls": round(calls[x].mean(), 2), "paths": {i: round(j / c.sum(), 3) for i, j in zip(p.tolist(), c.tolist())}}
    for price in a.prices:
        u = {x: f1[x] - price * calls[x] for x in f1}
        kg = router_name("kg", price)
        for other in [router_name("flat", price), router_name("kg_shuffled", price), "ask 2, differ: ask 2 more", "ask 2, differ: exchange + KG"]:
            if other in u:
                out["compare"][f"{kg} - {other}"] = {"utility": boot(u[kg] - u[other], groups), "f1": boot(f1[kg] - f1[other], groups),
                                                     "calls": round(float((calls[kg] - calls[other]).mean()), 2)}
    np.savez_compressed(os.path.join(a.out, f"per_question_{task}.npz"), qid=np.array([it.qid for it in items]), group=np.array(groups),
                        names=np.array(list(f1)), f1=np.stack(list(f1.values())), calls=np.stack(list(calls.values())))
    order = rank_agents(F1, AGENTS, first, partner)
    table = build_table(reader, items, gold, groups, folds, order, actions, 0)
    out["by_geometry"] = by_geometry(table, reader, order)
    if a.save_policy:
        import joblib
        scorer = fit_final_scorer(reader, items, gold, order, actions, 0)
        joblib.dump({p: ActionRouter(reader, order, actions, "kg", p, a.model, 0).fit(table, scorer) for p in a.prices},
                    os.path.join(a.out, f"policy_{task}.joblib"))
    write_json(out, os.path.join(a.out, f"summary_{task}.json"))
    log(f"{task}: done")
    return out


def report(results, a):
    L = ["# Router chọn hành động, đọc KG làm cảm biến", "",
         f"Tập validation, ngoài fold, {a.seeds} seed, bộ phân loại `{a.model}`, tối đa {a.max_calls} call mỗi câu. "
         "`@p` là giá một call: 0.01 nghĩa là thêm một call phải đáng ít nhất 1 điểm F1.", ""]
    for task, r in results.items():
        lost = [n for k, n in (("review", "KG tự soát"), ("exchange", "trao đổi"), ("kg_exchange", "trao đổi kèm bằng chứng KG")) if not r["known"][k]]
        L += [f"## {task} ({r['n']} câu)", "", f"Agent đầu: `{r['first']}`. Agent thứ hai cố định: `{r['partner'] or 'không, chọn theo thứ hạng'}`.", ""]
        if lost:
            L += [f"**Chưa có kết quả đã lưu cho: {', '.join(lost)}. Các hành động này đang tắt, nên bảng dưới chưa đánh giá đủ đề xuất.**", ""]
        L += ["| Cách làm | F1 | EM | Call/câu | Đường đi nhiều nhất |", "| :-- | --: | --: | --: | :-- |"]
        for x, p in r["policies"].items():
            top = ", ".join(f"{i} {j:.0%}" for i, j in sorted(p["paths"].items(), key=lambda z: -z[1])[:4])
            L.append(f"| {x} | {p['f1']:.1f} | {p['em']:.1f} | {p['calls']:.2f} | {top} |")
        L += ["", "| So sánh | F1 trừ giá call | F1 | Call/câu |", "| :-- | --: | --: | --: |"]
        L += [f"| {x} | {fmt_ci(c['utility'])} | {fmt_ci(c['f1'])} | {c['calls']:+.2f} |" for x, c in r["compare"].items()] + [""]
        L += ["F1 của từng hành động theo kiểu bất đồng của hai đáp án đầu:", "",
              "| Kiểu bất đồng | Câu | Dừng | Hỏi thêm 2 | Trao đổi | Trao đổi + KG |", "| :-- | --: | --: | --: | --: | --: |"]
        L += [f"| {g} | {v['n']} | " + " | ".join("-" if v[x] is None else f"{v[x]:.1f}" for x in ("stop", "ask", "exchange", "kg")) + " |"
              for g, v in r["by_geometry"].items()] + [""]
    L += ["Đường đi: `A` đáp án đầu, `a` hỏi thêm agent, `x` trao đổi, `k` bằng chứng KG. "
          "KG chỉ được coi là có ích khi `kg` hơn cả `flat` lẫn `kg_shuffled`."]
    with open(os.path.join(a.out, "report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_dir", required=True)
    p.add_argument("--moi1_work", default="", help="folder of Mới 1 that holds answers/*.jsonl")
    p.add_argument("--out", required=True)
    p.add_argument("--tasks", default=",".join(ORDER))
    p.add_argument("--prices", type=lambda s: [float(x) for x in s.split(",")], default=[0.0, 0.01, 0.02])
    p.add_argument("--model", choices=["lgbm", "logreg"], default="lgbm")
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--max_calls", type=int, default=4, choices=[2, 3, 4])
    p.add_argument("--limit", type=int, default=0, help="first N questions only, to try the code")
    p.add_argument("--save_policy", action="store_true")
    p.add_argument("--report_only", action="store_true", help="join the summaries of tasks that ran in separate processes")
    a = p.parse_args()
    a.out = os.path.abspath(a.out)
    os.makedirs(a.out, exist_ok=True)
    tasks = [t for t in a.tasks.split(",") if t]
    if a.report_only:
        found = {t: os.path.join(a.out, f"summary_{t}.json") for t in tasks}
        results = {t: read_json(x) for t, x in found.items() if os.path.exists(x)}
    else:
        if a.moi1_work and not glob.glob(os.path.join(a.moi1_work, "answers", "*.jsonl")):
            sys.exit(f"No answers/*.jsonl in {a.moi1_work}")
        r2 = load_round2(a.moi1_work) if a.moi1_work else {}
        dirs = locate_task_dirs(a.data_dir, tasks)
        results = {t: evaluate(t, dirs[t], r2, a) for t in tasks}
    report(results, a)
    log(f"report: {os.path.join(a.out, 'report.md')}")


if __name__ == "__main__":
    main()
