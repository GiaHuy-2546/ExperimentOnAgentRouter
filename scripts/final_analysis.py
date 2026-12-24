# -*- coding: utf-8 -*-
"""
Joins the output folders of the three upgrade runs and answers the questions no single run can answer. CPU only.

    python scripts/final_analysis.py --inputs <dir> [<dir> ...] --out /kaggle/working/final

  1. the 2x2 table (reading x router) on all datasets
  2. does the ranking of the LLMs carry over from English to Vietnamese?
  3. how many labelled questions are needed to weight the LLMs in a new language?
  4. asking LLMs one by one and stopping when two agree: quality against tokens
  5. exact vote against expected-F1 consensus (MBR)
  6. wrong answers to read by hand
"""
import argparse
import csv
import glob
import itertools
import json
import os
import random
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

import numpy as np
import torch

from agentrouter_train.batch_prompts import BASE_LLMS, REASON, SETTINGS, agent_id
from agentrouter_train.fast_router import AnswerTable, make_folds
from agentrouter_train.routing_utils import INVALID_VOTE_ANSWERS, aggregate_answers_exact, aggregate_answers_mbr
from agentrouter_train.text_utils import canon_for_match, f1_score
from run_upgrade import TASKS
from upgrade_report import EFFECT_NAMES, LLM_NAMES, VIEW_NAMES, Answers, boot, formula_router, paper_router, pools_of, read_json, show, usable, write_json

ORDER = ("hotpotqa", "newsqa", "vimqa", "viquad")


def find_runs(roots):
    """Folder and mode of every dataset. FULL comes before TEST, and a run with repaired answers before the run it repairs."""
    out, rank = {}, {}
    for root in roots:
        for path in sorted(glob.glob(os.path.join(root, "**", "run.json"), recursive=True)):
            info, folder = read_json(path), os.path.dirname(path)
            for t in info["tasks"]:
                # Of two fill runs, the later one has more trained routers for the dataset.
                fill = info["run"].startswith("fill")
                trained = len(glob.glob(os.path.join(folder, "router", "out", f"{t}__*.npz"))) if fill else 0
                new = (info["mode"] == "FULL", fill, trained, bool(info.get("redo")))
                if t not in out or new >= rank[t]:
                    out[t], rank[t] = (folder, info["mode"]), new
    return out


def llm_matrix(ans, view, llms):
    return np.stack([ans.f1(view, b, "raw") for b in llms], 1)


def weight_grid(k):
    return [np.exp(np.array(w)) for w in itertools.product((0.0, 1.0, 2.0, 3.0), repeat=k) if min(w) == 0.0]


def ranking(data):
    """Mean F1 of every LLM on every dataset, and how well the English order predicts the Vietnamese one."""
    rows, scores = {}, {}
    for t, (ans, view) in data.items():
        m = llm_matrix(ans, view, BASE_LLMS)
        scores[t] = m.mean(0)
        rows[t] = {b: round(100 * float(x), 1) for b, x in zip(BASE_LLMS, scores[t])}
    pairs = {}
    for a, b in itertools.combinations([t for t in ORDER if t in scores], 2):
        x, y = scores[a], scores[b]
        s = [np.sign((x[i] - x[j]) * (y[i] - y[j])) for i, j in itertools.combinations(range(len(x)), 2)]
        pairs[f"{a} / {b}"] = round(float(np.mean(s)), 2)
    return {"f1": rows, "kendall_tau": pairs}


def label_budget(ans, view, llms, budgets=(0, 5, 10, 20, 50, 100, 200), draws=300, transfer=None):
    """F1 on the other questions after choosing LLM weights on k labelled ones."""
    cols = [ans.column(view, b, "raw") for b in llms]
    table = AnswerTable([list(r) for r in zip(*cols)], ans.gold)
    grid = weight_grid(len(llms))
    n = len(ans.gold)
    score = np.stack([table.vote(torch.tensor(w, dtype=torch.float32).expand(n, -1)).numpy() for w in grid])
    rng, out = np.random.default_rng(0), {}
    even = next(i for i, w in enumerate(grid) if np.allclose(w, 1.0))
    prior = np.array([-0.0005 * np.abs(np.log(w)).sum() for w in grid])      # with no evidence, stay near equal weights
    for k in budgets:
        if k == 0:
            out[0] = round(100 * float(score[even].mean()), 1)
            continue
        if k >= n - 50:
            continue
        r = []
        for _ in range(draws):
            pick = rng.choice(n, k, replace=False)
            rest = np.setdiff1d(np.arange(n), pick)
            r.append(score[int((score[:, pick].mean(1) + prior).argmax()), rest].mean())
        out[k] = round(100 * float(np.mean(r)), 1)
    best = int(score.mean(1).argmax())
    res = {"f1_after_k_labels": out, "best_weights_all_data": dict(zip(llms, (grid[best] / grid[best].max()).round(2).tolist())),
           "best_possible": round(100 * float(score[best].mean()), 1)}
    if transfer is not None:
        res["weights_from_english"] = round(100 * float(score[transfer].mean()), 1)
    return res, best


def early_stop(ans, view, llms):
    """Ask the LLMs in the order that is best on the other folds, stop at the first two that agree."""
    folds = make_folds(ans.groups, 5)
    f1 = llm_matrix(ans, view, llms)
    col = [ans.column(view, b, "raw") for b in llms]
    tok = np.array([[(ans.record(view, b, "raw", q) or {}).get("pt", 0) + (ans.record(view, b, "raw", q) or {}).get("ct", 0) for b in llms] for q in ans.questions])
    got, cost, used = np.zeros(len(f1)), np.zeros(len(f1)), np.zeros(len(f1))
    for i in range(len(f1)):
        order = np.argsort(-f1[folds != folds[i]].mean(0))
        seen, final = {}, None
        for step, j in enumerate(order, 1):
            cost[i] += tok[i, j]
            key = canon_for_match(col[j][i])
            if key in INVALID_VOTE_ANSWERS:
                continue
            if key in seen:
                final = col[j][i]
                break
            seen[key] = col[j][i]
        used[i] = step
        got[i] = f1_score(final if final is not None else next(iter(seen.values()), ""), ans.gold[i])
    table = AnswerTable([list(r) for r in zip(*col)], ans.gold)
    even = table.vote(torch.ones(len(f1), len(llms))).numpy()
    return {"f1": round(100 * float(got.mean()), 1), "f1_ask_all": round(100 * float(even.mean()), 1), "difference": boot(got - even, ans.groups),
            "llms_asked": round(float(used.mean()), 2), "tokens_saved_percent": round(100 * (1 - cost.sum() / max(tok.sum(), 1)), 1)}


def consensus(ans, view, agents):
    exact, mbr = [], []
    rows = ans.matrix(view, agents)
    for row, g in zip(rows, ans.gold):
        a, p = dict(zip(agents, row)), {x: 1.0 for x in agents}
        exact.append(f1_score(aggregate_answers_exact(a, p), g))
        mbr.append(f1_score(aggregate_answers_mbr(a, p, exact_bonus=0.0, len_penalty=0.0), g))
    return {"exact_vote": round(100 * float(np.mean(exact)), 1), "expected_f1": round(100 * float(np.mean(mbr)), 1),
            "difference": boot(np.array(mbr) - np.array(exact), ans.groups)}


def errors(ans, view, agents, path, n=80):
    """A random sample of questions the equal vote gets wrong, with what every LLM said and whether the evidence was there."""
    rows = ans.matrix(view, agents)
    bad = []
    for q, row, g in zip(ans.questions, rows, ans.gold):
        pred = aggregate_answers_exact(dict(zip(agents, row)), {x: 1.0 for x in agents})
        if f1_score(pred, g) < 0.5:
            bad.append((q, row, g, pred))
    random.Random(0).shuffle(bad)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["question", "gold", "vote", "any_agent_right", "gold_in_text", "all_evidence_kept", *agents, "error_type (điền tay)"])
        for q, row, g, pred in bad[:n]:
            text = canon_for_match(q["views"].get(view, q["context"]))
            w.writerow([q["question"], g, pred, max(f1_score(a, g) for a in row) > 0.5, canon_for_match(g) in text, q["kept"].get(view), *row, ""])
    return {"wrong": len(bad), "share": round(100 * len(bad) / len(rows), 1),
            "some_agent_was_right": round(100 * float(np.mean([max(f1_score(a, g) for a in row) > 0.5 for _, row, g, _ in bad])), 1) if bad else None}


def figure(results, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [("reading_with_original_router", "Fixed reading"), ("router_on_current_reading", "Upgraded router"), ("both", "Both")]
    tasks = [t for t in ORDER if t in results and results[t]["effects"]]
    fig, ax = plt.subplots(figsize=(6.2, 0.62 * sum(len([k for k, _ in names if k in results[t]["effects"]]) for t in tasks) + 0.9))
    y, ticks, labels = 0, [], []
    for t in tasks:
        for key, text in names:
            d = results[t]["effects"].get(key)
            if not d:
                continue
            ax.plot([d[1], d[2]], [y, y], color="#33658a", lw=2)
            ax.plot(d[0], y, "o", color="#33658a", ms=6)
            ax.annotate(f"{d[0]:+.1f}", (d[0], y), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8)
            ticks.append(y); labels.append(f"{t}: {text}")
            y -= 1
        y -= 0.6
    ax.axvline(0, color="#888888", lw=1)
    ax.set_yticks(ticks, labels, fontsize=8)
    ax.set_xlabel("F1 change against the original pipeline, points (95% interval)", fontsize=8)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    fig.savefig(path.replace(".png", ".pdf"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--inputs", nargs="+", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    runs = find_runs(a.inputs)
    if not runs:
        sys.exit("Không tìm thấy output của run nào (cần file run.json).")
    missing = [t for t in ORDER if t not in runs]
    L = ["# Tổng hợp ba run", ""]
    if missing:
        L += [f"**Thiếu:** {', '.join(missing)}. Các bảng dưới đây chỉ tính trên phần đã có.", ""]
    if any(m == "TEST" for _, m in runs.values()):
        L += ["**Có output của bản TEST.** Không dùng các con số này để kết luận.", ""]

    per_run = {t: read_json(os.path.join(f, "results.json"))[t] for t, (f, _) in runs.items()}
    data = {t: (Answers(runs[t][0], t, TASKS[t]), TASKS[t]["readings"][-1]) for t in ORDER if t in runs}
    out = {"tasks": {t: {"folder": runs[t][0], "mode": runs[t][1]} for t in data}}

    L += ["## 1. Sửa khâu đọc hay nâng cấp router", "", "| Bộ dữ liệu | " + " | ".join(EFFECT_NAMES[k] for k in ("reading_with_original_router", "router_on_current_reading", "both")) + " |", "|---|---|---|---|"]
    for t in data:
        e = per_run[t]["effects"]
        L.append(f"| {t} | " + " | ".join(show(e[k]) if k in e else "không áp dụng" for k in ("reading_with_original_router", "router_on_current_reading", "both")) + " |")
    L += ["", "| Bộ dữ liệu | Cách đọc | Bỏ phiếu đều | Trọng số mỗi LLM | Trọng số mỗi agent | Router gốc | Cạnh công thức (không LLM) | Router nâng cấp | MLP | Bộ chấm đáp án |", "|---|---|---|---|---|---|---|---|---|---|"]
    for t in data:
        for name, pool in per_run[t]["pools"].items():
            if name.split("/")[0] == next(iter(pools_of(t, TASKS[t]))):
                m = pool["methods"]
                keys = ("equal", "llm_weights", "agent_weights", paper_router(TASKS[t]), formula_router(TASKS[t]), "upgraded", "mlp", "scorer")
                L.append(f"| {t} | {VIEW_NAMES[name.split('/')[1]]} | " + " | ".join(f"{m[k]['f1']:.1f}" if k in m else "" for k in keys) + " |")
    figure(per_run, os.path.join(a.out, "effects.png"))

    out["ranking"] = ranking(data)
    L += ["", "## 2. Thứ hạng LLM có giữ nguyên giữa hai ngôn ngữ không", "", "| Bộ dữ liệu | " + " | ".join(LLM_NAMES[b] for b in BASE_LLMS) + " |", "|---|" + "---|" * len(BASE_LLMS)]
    L += [f"| {t} | " + " | ".join(str(r[b]) for b in BASE_LLMS) + " |" for t, r in out["ranking"]["f1"].items()]
    L += ["", "Độ giống nhau của thứ hạng (Kendall, 1 là giống hệt, -1 là ngược hẳn): " + ", ".join(f"{k} {v}" for k, v in out["ranking"]["kendall_tau"].items()) + ".", ""]

    out["label_budget"], best = {}, {}
    for t in data:
        ans, view = data[t]
        source = {"vimqa": "hotpotqa", "viquad": "newsqa"}.get(t)
        out["label_budget"][t], best[t] = label_budget(ans, view, BASE_LLMS, transfer=best.get(source))
    ks = sorted({k for r in out["label_budget"].values() for k in r["f1_after_k_labels"]})
    L += ["## 3. Cần bao nhiêu câu có nhãn để chọn trọng số LLM", "", "| Bộ dữ liệu | " + " | ".join(f"{k} câu" for k in ks) + " | Trọng số học trên tiếng Anh |", "|---|" + "---|" * (len(ks) + 1)]
    L += [f"| {t} | " + " | ".join(str(r["f1_after_k_labels"].get(k, "")) for k in ks) + f" | {r.get('weights_from_english', '')} |" for t, r in out["label_budget"].items()]

    out["early_stop"] = {t: early_stop(*data[t], BASE_LLMS) for t in data}
    L += ["", "## 4. Hỏi lần lượt, dừng khi hai LLM trả lời giống nhau", "", "| Bộ dữ liệu | F1 khi dừng sớm | F1 khi hỏi cả bốn | Chênh lệch | Số LLM phải hỏi | Token tiết kiệm |", "|---|---|---|---|---|---|"]
    L += [f"| {t} | {r['f1']} | {r['f1_ask_all']} | {show(r['difference'])} | {r['llms_asked']} | {r['tokens_saved_percent']}% |" for t, r in out["early_stop"].items()]

    out["consensus"], out["errors"] = {}, {}
    for t in data:
        ans, view = data[t]
        agents = usable(ans, view, pools_of(t, TASKS[t])[next(iter(pools_of(t, TASKS[t])))][0])
        out["consensus"][t] = consensus(ans, view, agents)
        out["errors"][t] = errors(ans, view, [agent_id(b, "raw") for b in BASE_LLMS], os.path.join(a.out, f"errors_{t}.csv"))
    L += ["", "## 5. Bỏ phiếu khớp chữ hay đồng thuận theo F1 kỳ vọng (MBR)", "", "| Bộ dữ liệu | Khớp chữ | MBR | Chênh lệch |", "|---|---|---|---|"]
    L += [f"| {t} | {r['exact_vote']} | {r['expected_f1']} | {show(r['difference'])} |" for t, r in out["consensus"].items()]
    L += ["", "## 6. Câu còn sai", "", "| Bộ dữ liệu | Số câu sai | Tỷ lệ | Trong đó có LLM trả lời đúng |", "|---|---|---|---|"]
    L += [f"| {t} | {r['wrong']} | {r['share']}% | {r['some_agent_was_right']}% |" for t, r in out["errors"].items()]
    L += ["", "Mẫu tối đa 80 câu sai của mỗi bộ nằm trong `errors_<bộ>.csv`, cột cuối để điền loại lỗi.", ""]

    write_json(out, os.path.join(a.out, "final_results.json"))
    with open(os.path.join(a.out, "final_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
