# -*- coding: utf-8 -*-
"""
Automated Qualitative & Quantitative Error Analysis + Ablation / Pareto Aggregator for Section 6.
Compares Baseline vs Upgraded (AgentRouter+) predictions per question, categorizes fixes/regressions,
and extracts concrete EN & VN case studies ready for the 4-page ACL Short Paper.
"""
import argparse
import glob
import json
import os
import statistics
import sys
from collections import defaultdict
from typing import Any, Dict, List

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, _REPO_ROOT)

from agentrouter_train.routing_utils import parse_backbone_role


def load_preds(path: str) -> Dict[str, Dict[str, Any]]:
    out = {}
    if not path or not os.path.exists(path):
        return out
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                r = json.loads(line)
                out[r["qid_md5"]] = r
            except Exception:
                continue
    return out


def aggregate_seed_runs(pattern: str, split: str = "test") -> Dict[str, Any]:
    files = sorted(glob.glob(pattern))
    by_k_f1, by_k_em, by_k_lat = defaultdict(list), defaultdict(list), defaultdict(list)
    for fp in files:
        with open(fp, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                if rec.get("split") != split:
                    continue
                k = rec.get("topk")
                if isinstance(k, int):
                    by_k_f1[k].append(100.0 * float(rec["F1"]))
                    by_k_em[k].append(100.0 * float(rec["EM"]))
                    if "avg_latency_frac" in rec:
                        by_k_lat[k].append(100.0 * float(rec["avg_latency_frac"]))

    summary = {}
    for k in sorted(by_k_f1.keys()):
        f1s, ems = by_k_f1[k], by_k_em[k]
        lats = by_k_lat.get(k, [])
        summary[k] = {
            "runs": len(f1s),
            "F1_mean": round(statistics.mean(f1s), 2),
            "F1_std": round(statistics.stdev(f1s), 2) if len(f1s) > 1 else 0.0,
            "EM_mean": round(statistics.mean(ems), 2),
            "EM_std": round(statistics.stdev(ems), 2) if len(ems) > 1 else 0.0,
            "lat_pct": round(statistics.mean(lats), 1) if lats else None,
        }
    return summary


def aggregate_pareto(pattern: str, split: str = "test") -> List[Dict[str, Any]]:
    files = sorted(glob.glob(pattern))
    by_p = defaultdict(lambda: defaultdict(list))
    for fp in files:
        with open(fp, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                if rec.get("split") != split or "top_p" not in rec:
                    continue
                tp = float(rec["top_p"])
                by_p[tp]["F1"].append(100.0 * float(rec["F1"]))
                by_p[tp]["EM"].append(100.0 * float(rec["EM"]))
                by_p[tp]["avg_k"].append(float(rec["avg_k"]))
                by_p[tp]["avg_unique_bb"].append(float(rec["avg_unique_bb"]))
                by_p[tp]["lat_pct"].append(100.0 * float(rec["avg_latency_frac"]))
                by_p[tp]["total_calls"].append(float(rec["avg_total_llm_calls"]))

    rows = []
    for tp in sorted(by_p.keys()):
        d = by_p[tp]
        rows.append({
            "top_p": tp,
            "runs": len(d["F1"]),
            "F1_mean": round(statistics.mean(d["F1"]), 2),
            "F1_std": round(statistics.stdev(d["F1"]), 2) if len(d["F1"]) > 1 else 0.0,
            "EM_mean": round(statistics.mean(d["EM"]), 2),
            "EM_std": round(statistics.stdev(d["EM"]), 2) if len(d["EM"]) > 1 else 0.0,
            "avg_k": round(statistics.mean(d["avg_k"]), 2),
            "avg_unique_bb": round(statistics.mean(d["avg_unique_bb"]), 2),
            "lat_pct": round(statistics.mean(d["lat_pct"]), 1),
            "total_calls": round(statistics.mean(d["total_calls"]), 2),
        })
    return rows


def compare_predictions(base_preds: Dict[str, Dict], up_preds: Dict[str, Dict], max_cases: int = 8) -> Dict[str, Any]:
    common = sorted(set(base_preds.keys()) & set(up_preds.keys()))
    improved, regressed, both_right, both_wrong = [], [], 0, 0
    for qid in common:
        b, u = base_preds[qid], up_preds[qid]
        bf1, uf1 = float(b.get("F1", 0.0)), float(u.get("F1", 0.0))
        if uf1 > bf1 + 0.05:
            sel = u.get("selected_agents") or []
            improved.append({
                "qid_md5": qid,
                "question": u.get("question", ""),
                "gold": u.get("gold", ""),
                "baseline_pred": b.get("final_pred", ""),
                "baseline_F1": round(100.0 * bf1, 1),
                "upgraded_pred": u.get("final_pred", ""),
                "upgraded_F1": round(100.0 * uf1, 1),
                "k_used": u.get("k_used", len(sel)),
                "latency_pct": round(100.0 * float(u.get("latency_frac", 1.0)), 1),
                "unique_backbones": sorted({parse_backbone_role(a)[0] for a in sel}),
            })
        elif bf1 > uf1 + 0.05:
            regressed.append({
                "qid_md5": qid,
                "question": u.get("question", ""),
                "gold": u.get("gold", ""),
                "baseline_pred": b.get("final_pred", ""),
                "baseline_F1": round(100.0 * bf1, 1),
                "upgraded_pred": u.get("final_pred", ""),
                "upgraded_F1": round(100.0 * uf1, 1),
            })
        elif uf1 >= 0.99:
            both_right += 1
        else:
            both_wrong += 1

    improved.sort(key=lambda x: -(x["upgraded_F1"] - x["baseline_F1"]))
    regressed.sort(key=lambda x: -(x["baseline_F1"] - x["upgraded_F1"]))
    return {
        "n_common": len(common),
        "improved_count": len(improved),
        "regressed_count": len(regressed),
        "both_right": both_right,
        "both_wrong": both_wrong,
        "top_improved_cases": improved[:max_cases],
        "top_regressed_cases": regressed[:max_cases],
    }


def main():
    p = argparse.ArgumentParser(description="Aggregate ablation / Pareto results and extract error-analysis cases")
    p.add_argument("--task", type=str, required=True)
    p.add_argument("--baseline_correct", type=str, default="")
    p.add_argument("--baseline_incorrect", type=str, default="")
    p.add_argument("--upgraded_preds", type=str, default="")
    p.add_argument("--pareto_glob", type=str, default="")
    p.add_argument("--out_dir", type=str, required=True)
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    base = {}
    base.update(load_preds(args.baseline_correct))
    base.update(load_preds(args.baseline_incorrect))
    up = load_preds(args.upgraded_preds)

    comp = compare_predictions(base, up) if (base and up) else None
    pareto = aggregate_pareto(args.pareto_glob) if args.pareto_glob else []

    out_obj = {"task": args.task, "comparison": comp, "pareto": pareto}
    json_path = os.path.join(args.out_dir, f"error_analysis_{args.task}.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(out_obj, f, ensure_ascii=False, indent=2)

    lines = [f"# Error Analysis & Pareto Report — {args.task}", ""]
    if pareto:
        lines.append("## 1. Adaptive Top-p Cost–Accuracy Pareto Frontier")
        lines.append("")
        lines.append("| Top-p | F1 (%) | EM (%) | Avg #Agents | Unique BBs | Real Latency (%) | Total LLM Calls |")
        lines.append("| :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for r in pareto:
            f1_s = f"{r['F1_mean']:.2f}±{r['F1_std']:.2f}" if r["runs"] > 1 else f"{r['F1_mean']:.2f}"
            em_s = f"{r['EM_mean']:.2f}±{r['EM_std']:.2f}" if r["runs"] > 1 else f"{r['EM_mean']:.2f}"
            lines.append(
                f"| {r['top_p']:.2f} | **{f1_s}** | {em_s} | {r['avg_k']:.2f} | {r['avg_unique_bb']:.2f} "
                f"| {r['lat_pct']:.1f}% | {r['total_calls']:.1f} |"
            )
        lines.append("")

    if comp:
        lines.append("## 2. Head-to-Head Comparison (Baseline vs AgentRouter+)")
        lines.append(
            f"- Common test questions: **{comp['n_common']}** | Improved: **{comp['improved_count']}** "
            f"| Regressed: **{comp['regressed_count']}** | Both right: {comp['both_right']} | Both wrong: {comp['both_wrong']}"
        )
        lines.append("")
        lines.append("### Top Improved Case Studies")
        for i, c in enumerate(comp["top_improved_cases"], 1):
            lines.append(
                f"{i}. **Q:** {c['question']}  \n"
                f"   - **Gold:** `{c['gold']}` | **Baseline:** `{c['baseline_pred']}` ({c['baseline_F1']}%) "
                f"→ **AgentRouter+:** `{c['upgraded_pred']}` ({c['upgraded_F1']}%) "
                f"[k={c['k_used']}, lat={c['latency_pct']}%, bbs={c['unique_backbones']}]"
            )
        lines.append("")

    md_path = os.path.join(args.out_dir, f"error_analysis_{args.task}.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"[OK] Saved error analysis -> {md_path}")


if __name__ == "__main__":
    main()
