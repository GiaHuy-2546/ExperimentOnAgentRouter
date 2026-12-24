# -*- coding: utf-8 -*-
"""
Tables and report of an upgrade run. CPU only, can be rerun on a saved output folder:

    python scripts/upgrade_report.py --work /kaggle/working/hotpotqa

Every number is out of fold: weights, routers, the choice of the best LLM and the answer scorer never see the passage
they are tested on. Intervals are 95% paired bootstrap intervals over passages.
"""
import argparse
import glob
import itertools
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import torch

from agentrouter_train.batch_prompts import (
    BASE_LLMS, LLMS, REASON, SETTINGS, agent_id, is_vi_yes_no_question, normalize_vi_yes_no,
)
from agentrouter_train.fast_router import SPECS, AnswerTable, make_folds
from agentrouter_train.routing_utils import aggregate_answers_exact, aggregate_answers_mbr, parse_backbone_role
from agentrouter_train.text_utils import canon_for_match, exact_match, f1_score

LLM_NAMES = {"qwen2p5_3b": "Qwen2.5-3B", "llama3p2_3b": "Llama-3.2-3B", "phi3p5_mini": "Phi-3.5-mini", "gemma2_2b": "Gemma-2-2B",
             "vylinh_3b": "Arcee-VyLinh"}
VIEW_NAMES = {"cut": "cắt đầu đuôi (hiện tại)", "tfidf": "TF-IDF chọn đoạn", "graph": "đồ thị chọn đoạn", "full": "không cắt"}
SPEC_NAMES = {"original": "Router gốc", "original_fixed": "Router gốc, sửa thứ tự cạnh", "original_e5": "Router gốc, E5, cạnh do LLM chọn",
              "original_e5_fixed": "Router gốc, E5, cạnh do LLM chọn, sửa thứ tự cạnh",
              "formula": "Cạnh công thức (không LLM)", "formula_fixed": "Cạnh công thức, sửa thứ tự cạnh", "upgraded": "Router nâng cấp",
              "bipartite": "Đồ thị không có thực thể", "mlp": "MLP trên câu hỏi"}


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1, default=float)


# --------------------------------------------------------------------------------------------------
# Answers
# --------------------------------------------------------------------------------------------------
def load_answers(work, task):
    """{(view, llm, setting): {qid: record}}"""
    out = defaultdict(dict)
    for path in sorted(glob.glob(os.path.join(work, "answers", "*.jsonl"))):
        with open(path, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if r["task"] == task and "ans" in r:
                    out[(r["view"], r["llm"], r["set"])][r["qid"]] = r
    return out


class Answers:
    def __init__(self, work, task, cfg):
        self.task, self.cfg = task, cfg
        self.questions = read_json(os.path.join(work, task, "questions.json"))
        self.data = load_answers(work, task)
        self.gold = [self.clean(q["gold"], q) for q in self.questions]
        self.groups = [q["group"] for q in self.questions]

    def clean(self, ans, q):
        return normalize_vi_yes_no(ans, q["question"]) if self.task == "vimqa" else ans

    def record(self, view, llm, setting, q):
        r = self.data.get((view, llm, setting), {}).get(q["qid"])
        if r is None and self.task == "newsqa" and view == "full" and q["chars"] <= self.cfg["budget"]:
            r = self.data.get(("cut", llm, setting), {}).get(q["qid"])       # the passage was never cut
        return r

    def column(self, view, llm, setting, clean=True):
        rec = [self.record(view, llm, setting, q) for q in self.questions]
        return [("" if r is None else self.clean(r["ans"], q) if clean else r["ans"]) for r, q in zip(rec, self.questions)]

    def share(self, view, llm, setting):
        return sum(self.record(view, llm, setting, q) is not None for q in self.questions) / max(len(self.questions), 1)

    def f1(self, view, llm, setting, clean=True):
        gold = self.gold if clean else [q["gold"] for q in self.questions]
        return np.array([f1_score(a, g) for a, g in zip(self.column(view, llm, setting, clean), gold)])

    def matrix(self, view, agents):
        cols = [self.column(view, *parse_backbone_role(a)) for a in agents]
        return [list(r) for r in zip(*cols)]


def paper_router(cfg):
    """Method key of the router as in the paper, with entities chosen by an LLM. Vietnamese keeps it under `original_e5`."""
    return "original" if cfg["lang"] == "en" else "original_e5"


def formula_router(cfg):
    """Method key of the released router on edges chosen by a formula. Vietnamese keeps it under `original`."""
    return "formula" if cfg["lang"] == "en" else "original"


def method_names(cfg):
    if cfg["lang"] == "en":
        return {**METHOD_NAMES, "original_e5": "Router gốc, đổi BERT sang E5", "original_e5_fixed": "Router gốc, đổi BERT sang E5, sửa thứ tự cạnh"}
    return {**METHOD_NAMES, "original": SPEC_NAMES["formula"], "original_fixed": SPEC_NAMES["formula_fixed"],
            "original_e5": "Router gốc (E5, cạnh do LLM chọn)", "original_e5_fixed": "Router gốc, sửa thứ tự cạnh"}


def pools_of(task, cfg):
    """Answer pools and the readings on which routers are trained. The same two pools and all routers for every dataset."""
    team = [agent_id(b, s) for b in BASE_LLMS for s in SETTINGS]
    lean = [agent_id(b, s) for b in BASE_LLMS for s in ("raw", REASON)]
    specs = tuple(s for s in SPECS if cfg["lang"] == "en" or not s.startswith("formula"))
    pools = {"team24": (team, cfg["readings"], specs),
             "lean8": (lean, tuple(v for v in cfg["readings"] if v in cfg["reason"]), specs)}
    if "vylinh_3b" in cfg["llms"]:
        swap = [agent_id(b, s) for b in ("qwen2p5_3b", "llama3p2_3b", "gemma2_2b", "vylinh_3b") for s in ("raw", REASON)]
        pools["vylinh8"] = (swap, cfg["readings"][-1:], ("upgraded", "mlp"))
    return pools


def usable(ans, view, agents, need=0.97):
    """Agents of a pool with enough answers. A whole LLM or a whole setting is dropped, so the pool stays a full grid."""
    llms = list(dict.fromkeys(parse_backbone_role(a)[0] for a in agents))
    sets = list(dict.fromkeys(parse_backbone_role(a)[1] for a in agents))
    ok = {(b, s): ans.share(view, b, s) >= need for b in llms for s in sets}
    while llms and sets and not all(ok[(b, s)] for b in llms for s in sets):
        bad_l = max(llms, key=lambda b: sum(not ok[(b, s)] for s in sets) / len(sets))
        bad_s = max(sets, key=lambda s: sum(not ok[(b, s)] for b in llms) / len(llms))
        share_l = sum(not ok[(bad_l, s)] for s in sets) / len(sets)
        share_s = sum(not ok[(b, bad_s)] for b in llms) / len(llms)
        (llms.remove(bad_l) if share_l >= share_s else sets.remove(bad_s))
    return [agent_id(b, s) for b in llms for s in sets]


def make_tables(work, task, cfg, seeds, folds, epochs=None):
    """Write one answer table per pool and return the router trainings to run, most important first."""
    ans, jobs = Answers(work, task, cfg), []
    for pool, (agents, readings, specs) in pools_of(task, cfg).items():
        for view in readings:
            have = usable(ans, view, agents)
            if len(have) < len(agents):
                print(f"[tables] {task} {pool} {view}: {len(agents) - len(have)} of {len(agents)} agents left out, answers missing", flush=True)
            if len(have) < 2:
                continue
            name = f"table_{task}_{pool}_{view}.json"
            table = {"task": task, "pool": pool, "agents": have, "qids": [q["qid"] for q in ans.questions], "gold": ans.gold,
                     "groups": ans.groups, "answers": {view: ans.matrix(view, have)}}
            path = os.path.join(work, "router", name)
            kept = os.path.exists(path) and read_json(path) == table         # routers of an earlier run saw these very answers
            write_json(table, path)
            for spec in specs:
                old = os.path.join(work, "router", "out", f"{task}__{pool}__{view}__{spec}.npz")
                if os.path.exists(old):
                    if kept:
                        continue
                    print(f"[tables] {os.path.basename(old)} was trained on other answers, training it again", flush=True)
                    os.remove(old)
                jobs.append({"name": f"{task}__{pool}__{view}__{spec}", "task": task, "pool": pool, "reading": view,
                             "spec": spec, "seeds": seeds, "folds": folds, "epochs": epochs, "table": name})
    main_pool = next(iter(pools_of(task, cfg)))
    slow = {"original": 0, "original_fixed": 1, "original_e5": 2, "original_e5_fixed": 3, "formula": 0, "formula_fixed": 1, "upgraded": 4, "bipartite": 5, "mlp": 6}
    jobs.sort(key=lambda j: (j["pool"] != main_pool, slow[j["spec"]]))
    return jobs


# --------------------------------------------------------------------------------------------------
# Statistics and simple baselines
# --------------------------------------------------------------------------------------------------
def boot(diff, groups, n=4000, seed=0):
    """Mean difference in points with a 95% interval. Whole passages are resampled."""
    diff = np.asarray(diff, float) * 100
    ids = {g: i for i, g in enumerate(dict.fromkeys(groups))}
    g = np.array([ids[x] for x in groups])
    s, c = np.bincount(g, diff), np.bincount(g).astype(float)
    pick = np.random.default_rng(seed).integers(0, len(s), (n, len(s)))
    m = s[pick].sum(1) / c[pick].sum(1)
    return [round(float(diff.mean()), 2), round(float(np.percentile(m, 2.5)), 2), round(float(np.percentile(m, 97.5)), 2)]


def show(d):
    return f"{d[0]:+.1f} [{d[1]:+.1f}; {d[2]:+.1f}]"


def fixed_weights(table, agents, folds):
    """One weight per LLM, chosen on the training folds. Returns the out-of-fold F1 and EM, and the weights on all data."""
    llms = list(dict.fromkeys(parse_backbone_role(a)[0] for a in agents))
    of = np.array([llms.index(parse_backbone_role(a)[0]) for a in agents])
    levels = (0.0, 1.0, 2.0, 3.0) if len(llms) > 4 else (0.0, 0.5, 1.0, 1.5, 2.0, 3.0)
    grid = [np.exp(np.array(w)) for w in itertools.product(levels, repeat=len(llms)) if min(w) == 0.0]
    n = table.f1.size(0)
    f1, em = np.zeros((len(grid), n), np.float32), np.zeros((len(grid), n), np.float32)
    for i, w in enumerate(grid):
        t = torch.tensor(w[of], dtype=torch.float32).expand(n, -1)
        f1[i], em[i] = table.vote(t).numpy(), table.vote(t, metric="em").numpy()
    of1, oem = np.zeros(n), np.zeros(n)
    for k in set(folds.tolist()):
        best = f1[:, folds != k].mean(1).argmax()
        of1[folds == k], oem[folds == k] = f1[best, folds == k], em[best, folds == k]
    w = grid[int(f1.mean(1).argmax())]
    return of1, oem, dict(zip(llms, (w / w.max()).round(2).tolist()))


def agent_weights(table, folds):
    """F1 and EM of a vote with one fixed weight per agent. The weights are searched one agent at a time on the training folds."""
    f1, (n, m), known = table.f1.numpy(), table.f1.shape, {}

    def score(x):
        if x not in known:
            known[x] = table.vote(torch.tensor(np.exp(np.array(x)), dtype=torch.float32).expand(n, -1)).numpy()
        return known[x]

    of1, oem = np.zeros(n), np.zeros(n)
    for k in sorted(set(folds.tolist())):
        train, best = folds != k, None
        average = f1[train].mean(0)
        for x in ((1.0,) * m, tuple(np.where(average > np.median(average), 2.0, 0.0).tolist())):
            s = score(x)[train].mean()
            for _ in range(4):
                moved = False
                for j in range(m):
                    for level in (0.0, 0.5, 1.0, 1.5, 2.0, 3.0):
                        y = x[:j] + (level,) + x[j + 1:]
                        c = score(y)[train].mean()
                        if c > s + 1e-9:
                            x, s, moved = y, c, True
                if not moved:
                    break
            if best is None or s > best[1]:
                best = (x, s)
        w = torch.tensor(np.exp(np.array(best[0])), dtype=torch.float32).expand(n, -1)
        of1[~train], oem[~train] = score(best[0])[~train], table.vote(w, metric="em").numpy()[~train]
    return of1, oem


def best_agent(table, agents, folds):
    f1, em = table.f1.numpy(), table.em.numpy()
    of1, oem, picks = np.zeros(len(f1)), np.zeros(len(f1)), []
    for k in sorted(set(folds.tolist())):
        j = int(f1[folds != k].mean(0).argmax())
        picks.append(agents[j])
        of1[folds == k], oem[folds == k] = f1[folds == k, j], em[folds == k, j]
    return of1, oem, max(set(picks), key=picks.count)


# --------------------------------------------------------------------------------------------------
# One dataset
# --------------------------------------------------------------------------------------------------
def score_task(work, task, cfg):
    ans = Answers(work, task, cfg)
    qs, gr = ans.questions, ans.groups
    res = {"questions": len(qs), "passages": len(set(gr)), "longer_than_budget": sum(q["chars"] > cfg["budget"] for q in qs)}

    # 1. Reading: same LLM, same prompt, only the text changes
    views = [v for v in ("cut", "tfidf", "graph", "full") if v in cfg["direct"]]
    reading, per_q = {}, {}
    for v in views:
        kept = [q["kept"].get(v) for q in qs if q["kept"].get(v) is not None]
        row = {"evidence_kept": round(100 * float(np.mean(kept)), 1) if kept else None, "f1": {}}
        for b in cfg["llms"]:
            if ans.share(v, b, "raw") > 0.97:
                per_q[(v, b)] = ans.f1(v, b, "raw")
                row["f1"][b] = round(100 * float(per_q[(v, b)].mean()), 2)
        reading[v] = row
    shared = [b for b in cfg["llms"] if all((v, b) in per_q for v in views)]
    for v in views:
        if shared:
            m = np.mean([per_q[(v, b)] for b in shared], 0)
            reading[v]["average"] = round(100 * float(m.mean()), 2)
            reading[v]["vs_cut"] = boot(m - np.mean([per_q[("cut", b)] for b in shared], 0), gr)
    if "graph" in views and "tfidf" in views and shared:
        reading["graph"]["vs_tfidf"] = boot(np.mean([per_q[("graph", b)] - per_q[("tfidf", b)] for b in shared], 0), gr)
    res["reading"], res["reading_average_over"] = reading, shared

    # 2. Writing the reasoning down
    reason = {}
    for v in cfg["reason"]:
        rows, diffs = {}, []
        for b in cfg["llms"]:
            if ans.share(v, b, "raw") > 0.97 and ans.share(v, b, REASON) > 0.97:
                a, r = ans.f1(v, b, "raw"), ans.f1(v, b, REASON)
                diffs.append(r - a)
                rows[b] = {"direct": round(100 * float(a.mean()), 2), "reason": round(100 * float(r.mean()), 2), "gain": boot(r - a, gr)}
        if diffs:
            reason[v] = {"by_llm": rows, "average_gain": boot(np.mean(diffs, 0), gr)}
    res["reasoning"] = reason

    # 3. Voting rules and routers
    res["pools"], keep = {}, {}
    for pool, (agents, readings, specs) in pools_of(task, cfg).items():
        for v in readings:
            path = os.path.join(work, "router", f"table_{task}_{pool}_{v}.json")
            if not os.path.exists(path):
                continue
            t = read_json(path)
            table, names = AnswerTable(t["answers"][v], t["gold"]), t["agents"]
            runs, folds = {}, None
            for f in sorted(glob.glob(os.path.join(work, "router", "out", f"{task}__{pool}__{v}__*.npz"))):
                z = np.load(f)
                folds = z["folds"]
                runs[os.path.basename(f)[:-4].split("__")[3]] = list(torch.from_numpy(z["probs"]))
            if folds is None:
                folds = make_folds(gr, 5)
            n = len(qs)
            even = torch.ones(n, len(names))
            m = {"equal": (table.vote(even).numpy(), table.vote(even, metric="em").numpy())}
            f, e, who = best_agent(table, names, folds)
            m["best_agent"] = (f, e)
            f, e, weights = fixed_weights(table, names, folds)
            m["llm_weights"] = (f, e)
            m["agent_weights"] = agent_weights(table, folds)
            for spec in specs:
                if runs.get(spec):
                    m[spec] = (np.mean([table.vote(p).numpy() for p in runs[spec]], 0),
                               np.mean([table.vote(p, metric="em").numpy() for p in runs[spec]], 0))
            chosen = _scorer(qs, t, v, names, folds, 1 if len(qs) < 200 else 3)
            if chosen:
                m["scorer"] = tuple(np.mean([[fn(a, g) for a, g in zip(c, t["gold"])] for c in chosen], 0) for fn in (f1_score, exact_match))
            m["oracle"] = (table.f1.max(1).values.numpy(), table.em.max(1).values.numpy())
            keep[(pool, v)] = m
            out = {k: {"f1": round(100 * float(x.mean()), 2), "em": round(100 * float(y.mean()), 2)} for k, (x, y) in m.items()}
            for k, (x, _) in m.items():
                if k not in ("equal", "oracle"):
                    out[k]["vs_equal"] = boot(x - m["equal"][0], gr)
                if k not in ("llm_weights", "oracle", "equal"):
                    out[k]["vs_llm_weights"] = boot(x - m["llm_weights"][0], gr)
                if k not in ("agent_weights", "oracle", "equal"):
                    out[k]["vs_agent_weights"] = boot(x - m["agent_weights"][0], gr)
            out["best_agent"]["agent"] = who
            out["llm_weights"]["weights"] = weights
            for k, ps in runs.items():
                out[k]["seeds"] = len(ps)
                out[k]["seed_f1"] = [round(100 * float(table.vote(p).mean()), 2) for p in ps]
            res["pools"][f"{pool}/{v}"] = {"agents": len(names), "methods": out}

    # 4. The 2x2 question: reading against router
    pool = next(iter(pools_of(task, cfg)))
    old, new = cfg["readings"][0], cfg["readings"][-1]
    a, b = keep.get((pool, old)), keep.get((pool, new))
    eff = {}
    P, F = paper_router(cfg), formula_router(cfg)
    if a and P in a and "upgraded" in a:
        eff["router_on_current_reading"] = boot(a["upgraded"][0] - a[P][0], gr)
    if b and P in b and "upgraded" in b:
        if new != old:
            eff["router_on_fixed_reading"] = boot(b["upgraded"][0] - b[P][0], gr)
        eff["edge_order_fix"] = boot(b[P + "_fixed"][0] - b[P][0], gr) if P + "_fixed" in b else None
        eff["original_e5"] = boot(b["original_e5"][0] - b[P][0], gr) if P != "original_e5" and "original_e5" in b else None
        eff["formula_edges"] = boot(b[F][0] - b[P][0], gr) if F in b else None
        eff["entities_in_graph"] = boot(b["upgraded"][0] - b["bipartite"][0], gr) if "bipartite" in b else None
        eff["graph_vs_mlp"] = boot(b["upgraded"][0] - b["mlp"][0], gr) if "mlp" in b else None
    if a and b and new != old:
        eff["reading_with_equal_vote"] = boot(b["equal"][0] - a["equal"][0], gr)
        if P in a and P in b:
            eff["reading_with_original_router"] = boot(b[P][0] - a[P][0], gr)
        if "upgraded" in b and P in a:
            eff["both"] = boot(b["upgraded"][0] - a[P][0], gr)
    res["effects"] = {k: v for k, v in eff.items() if v}

    # Paired comparisons on the same questions: formula edges against LLM edges, and the lean pool against the team.
    res["formula_vs_llm"] = {f"{p}/{v}": {k: boot(m[F + s][0] - m[P + s][0], gr) for k, s in (("as_released", ""), ("fixed_order", "_fixed"))
                                          if F + s in m and P + s in m} for (p, v), m in keep.items()}
    res["formula_vs_llm"] = {k: x for k, x in res["formula_vs_llm"].items() if x}
    res["lean8_vs_team24"] = {v: {k: boot(m[k][0] - keep[("team24", v)][k][0], gr) for k in m if k != "oracle" and k in keep[("team24", v)]}
                              for (p, v), m in keep.items() if p == "lean8" and ("team24", v) in keep}

    # 5. Yes/no questions of ViMQA, which hide the quality of the rest
    if task == "vimqa":
        yn = np.array([is_vi_yes_no_question(q["question"]) for q in qs])
        block = {"share": round(100 * float(yn.mean()), 1),
                 "always_yes_f1": round(100 * float(np.mean([g == "đúng" for g, y in zip(ans.gold, yn) if y])), 1) if yn.any() else None}
        for (p, v), m in keep.items():
            if p == pool:
                block[v] = {k: {"yes_no": round(100 * float(x[yn].mean()), 1) if yn.any() else None, "other": round(100 * float(x[~yn].mean()), 1)}
                            for k, (x, _) in m.items() if k in ("equal", "llm_weights", "agent_weights", "original", "original_e5", "formula", "upgraded", "scorer", "best_agent")}
        strict = {v: round(100 * float(np.mean([ans.f1(v, b, "raw", clean=False).mean() for b in shared])), 2) for v in views if shared}
        block["average_without_mapping_co_to_dung"] = strict
        res["yes_no"] = block

    # 6. Cost
    timing = defaultdict(lambda: [0, 0.0, 0, 0])
    path = os.path.join(work, "llm_timing.jsonl")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                if r["task"] == task:
                    x = timing[(r["llm"], r["kind"])]
                    x[0] += r["n"]; x[1] += r["sec"]; x[2] += r["pt"]; x[3] += r["ct"]
    res["cost"] = {f"{k[0]}/{k[1]}": {"answers": x[0], "gpu_seconds_each": round(x[1] / max(x[0], 1), 3), "prompt_tokens": round(x[2] / max(x[0], 1)),
                                      "output_tokens": round(x[3] / max(x[0], 1), 1)} for k, x in sorted(timing.items())}
    return res


def _scorer(questions, table, view, names, folds, seeds):
    from agentrouter_train.answer_scorer import cross_validated_answers
    try:
        rows = [dict(q, gold=g) for q, g in zip(questions, table["gold"])]
        return cross_validated_answers(rows, table["answers"][view], names, folds, seeds)
    except Exception as e:
        print(f"[report] answer scorer skipped: {type(e).__name__}: {e}", flush=True)
        return None


# --------------------------------------------------------------------------------------------------
# Text
# --------------------------------------------------------------------------------------------------
METHOD_NAMES = {"best_agent": "Một agent tốt nhất", "equal": "Bỏ phiếu đều", "llm_weights": "Một trọng số cố định mỗi LLM",
                "agent_weights": "Một trọng số cố định mỗi agent", "scorer": "Bộ chấm đáp án",
                "oracle": "Trần (luôn chọn đúng)", **SPEC_NAMES}
EFFECT_NAMES = {
    "reading_with_equal_vote": "Sửa khâu đọc, bỏ phiếu đều", "reading_with_original_router": "Sửa khâu đọc, giữ router gốc",
    "router_on_current_reading": "Nâng cấp router, đọc như hiện tại", "router_on_fixed_reading": "Nâng cấp router, đọc đã sửa",
    "both": "Sửa cả hai", "edge_order_fix": "Chỉ sửa thứ tự cạnh của router gốc", "entities_in_graph": "Thêm thực thể vào đồ thị (so với đồ thị chỉ có câu hỏi và agent)",
    "graph_vs_mlp": "Router nâng cấp so với MLP",
    "original_e5": "Router gốc: đổi BERT sang E5 (chỉ tiếng Anh)",
    "formula_edges": "Router gốc: thay cạnh do LLM chọn bằng cạnh công thức",
}


def render(task, cfg, r):
    names = method_names(cfg)
    L = [f"## {task}", "", f"{r['questions']} câu trên {r['passages']} bài đọc, {r['longer_than_budget']} bài dài hơn {cfg['budget']} ký tự.", ""]
    if r["effects"]:
        L += ["### Mỗi thay đổi góp bao nhiêu điểm F1", "", "| Thay đổi | F1 thêm được |", "|---|---|"]
        L += [f"| {EFFECT_NAMES[k]} | {show(r['effects'][k])} |" for k in EFFECT_NAMES if k in r["effects"]] + [""]
    L += ["### Khâu đọc (trả lời thẳng)", "", "| Cách đọc | Giữ đủ bằng chứng | " + " | ".join(LLM_NAMES[b] for b in cfg["llms"]) + " | Trung bình | So với cắt |",
          "|---|---|" + "---|" * (len(cfg["llms"]) + 2)]
    for v, row in r["reading"].items():
        L.append(f"| {VIEW_NAMES[v]} | {'' if row['evidence_kept'] is None else str(row['evidence_kept']) + '%'} | "
                 + " | ".join(f"{row['f1'][b]:.1f}" if b in row["f1"] else "" for b in cfg["llms"])
                 + f" | {row.get('average', '')} | {show(row['vs_cut']) if v != 'cut' and 'vs_cut' in row else ''} |")
    L += ["", f"Cột trung bình tính trên {len(r['reading_average_over'])} LLM có đủ mọi cách đọc.", ""]
    if r["reading"].get("graph", {}).get("vs_tfidf"):
        L += [f"Đồ thị so với TF-IDF, cùng số ký tự: {show(r['reading']['graph']['vs_tfidf'])}.", ""]
    if r["reasoning"]:
        L += ["### Viết suy luận trước khi trả lời", "", "| Cách đọc | LLM | Trả lời thẳng | Có suy luận | Thêm được |", "|---|---|---|---|---|"]
        for v, x in r["reasoning"].items():
            L += [f"| {VIEW_NAMES[v]} | {LLM_NAMES[b]} | {y['direct']:.1f} | {y['reason']:.1f} | {show(y['gain'])} |" for b, y in x["by_llm"].items()]
            L.append(f"| {VIEW_NAMES[v]} | **trung bình** | | | {show(x['average_gain'])} |")
        L.append("")
    for name, p in r["pools"].items():
        pool, v = name.split("/")
        L += [f"### Chọn đáp án: {p['agents']} agent ({pool}), {VIEW_NAMES[v]}", "", "| Cách chọn | F1 | EM | So với bỏ phiếu đều | So với trọng số mỗi LLM | So với trọng số mỗi agent |", "|---|---|---|---|---|---|"]
        for k in names:
            if k in p["methods"]:
                x = p["methods"][k]
                L.append(f"| {names[k]} | {x['f1']:.1f} | {x['em']:.1f} | {show(x['vs_equal']) if 'vs_equal' in x else ''} | {show(x['vs_llm_weights']) if 'vs_llm_weights' in x else ''} | {show(x['vs_agent_weights']) if 'vs_agent_weights' in x else ''} |")
        w = p["methods"]["llm_weights"]["weights"]
        L += ["", "Trọng số LLM học được: " + ", ".join(f"{LLM_NAMES[b]} {x}" for b, x in w.items()) + ".", ""]
    if r.get("formula_vs_llm"):
        L += ["### Cạnh công thức so với cạnh do LLM chọn (cùng câu hỏi, cùng embedding)", "",
              "| Đội và cách đọc | Code gốc | Sửa thứ tự cạnh |", "|---|---|---|"]
        for name, x in r["formula_vs_llm"].items():
            pool, v = name.split("/")
            L.append(f"| {pool}, {VIEW_NAMES[v]} | " + " | ".join(show(x[k]) if k in x else "" for k in ("as_released", "fixed_order")) + " |")
        L.append("")
    if r.get("lean8_vs_team24"):
        L += ["### Đội 8 (có suy luận) so với đội 24", "", "| Cách chọn | " + " | ".join(VIEW_NAMES[v] for v in r["lean8_vs_team24"]) + " |",
              "|---|" + "---|" * len(r["lean8_vs_team24"])]
        for k in names:
            row = [x.get(k) for x in r["lean8_vs_team24"].values()]
            if any(row):
                L.append(f"| {names[k]} | " + " | ".join(show(d) if d else "" for d in row) + " |")
        L.append("")
    if "yes_no" in r:
        y = r["yes_no"]
        L += ["### Câu đúng/không của ViMQA", "", f"Chiếm {y['share']}% số câu. Luôn trả lời \"đúng\" được {y['always_yes_f1']} điểm trên nhóm này.", "",
              "| Cách đọc | Cách chọn | Câu đúng/không | Câu còn lại |", "|---|---|---|---|"]
        for v in cfg["readings"]:
            for k, x in y.get(v, {}).items():
                L.append(f"| {VIEW_NAMES[v]} | {names[k]} | {x['yes_no']} | {x['other']} |")
        L += ["", "F1 trung bình nếu không tính \"có\" là \"đúng\": " + ", ".join(f"{VIEW_NAMES[v]} {x}" for v, x in y["average_without_mapping_co_to_dung"].items()) + ".", ""]
    if r["cost"]:
        L += ["### Chi phí", "", "| LLM và loại câu hỏi | Số lần gọi | Giây GPU mỗi lần | Token vào | Token ra |", "|---|---|---|---|---|"]
        L += [f"| {k} | {x['answers']} | {x['gpu_seconds_each']} | {x['prompt_tokens']} | {x['output_tokens']} |" for k, x in r["cost"].items()] + [""]
    return L


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--work", required=True)
    a = p.parse_args()
    from run_upgrade import TASKS
    info = read_json(os.path.join(a.work, "run.json"))
    result, lines = {"run": info}, [f"# Kết quả run {info['run']} ({info['mode']})", ""]
    if info["mode"] == "TEST":
        lines += ["Bản TEST chỉ kiểm tra đường chạy. Số câu quá ít, không dùng các con số này để kết luận.", ""]
    for task in info["tasks"]:
        r = score_task(a.work, task, TASKS[task])
        result[task] = r
        lines += render(task, TASKS[task], r)
    use = os.path.join(a.work, "gpu_usage.json")
    if os.path.exists(use):
        u = read_json(use)
        if u and len(u[0]) >= 5:
            result["gpu_busy_percent"] = [round(sum(x[1 + 2 * g] for x in u) / len(u), 1) for g in range(2)]
            lines += [f"GPU bận trung bình {result['gpu_busy_percent'][0]:.0f}% và {result['gpu_busy_percent'][1]:.0f}%.", ""]
    write_json(result, os.path.join(a.work, "results.json"))
    with open(os.path.join(a.work, "report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))
    main()
