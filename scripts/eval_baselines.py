# -*- coding: utf-8 -*-
"""
Compute heuristic baselines (Average, Majority Vote, Best LLM, Best Agent, Oracle),
per-agent 4x6 breakdown (Tables 5 & 6), cache health check, and aggregate multi-seed
AgentRouter results (Table 2 style) into JSON & Markdown reports.
"""
import argparse
import glob
import hashlib
import importlib.util
import json
import os
import re
import statistics
import sys
import types
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Tuple

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, _REPO_ROOT)

try:
    from agentrouter_train.text_utils import canon_for_match, exact_match, f1_score
except ImportError:
    _tu_path = os.path.join(_REPO_ROOT, "agentrouter_train", "text_utils.py")
    _spec = importlib.util.spec_from_file_location("_text_utils", _tu_path)
    _tu = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_tu)
    canon_for_match, exact_match, f1_score = _tu.canon_for_match, _tu.exact_match, _tu.f1_score

INVALID_ANSWERS = {
    "", "no answer", "unanswerable", "none", "null", "n/a", "unknown",
    "không có câu trả lời", "không xác định", "không thể trả lời",
}


def load_graphs_any(pt_path: str = "", json_dir: str = "") -> List[Any]:
    """Load graph metadata from PyG .pt (if provided) or directly from *.graph.json directory."""
    if pt_path and os.path.exists(pt_path):
        from agentrouter_train.io_utils import load_pyg
        return load_pyg(pt_path)
    if json_dir and os.path.isdir(json_dir):
        files = sorted(glob.glob(os.path.join(json_dir, "*.graph.json")))
        out = []
        for fp in files:
            with open(fp, "r", encoding="utf-8") as f:
                g = json.load(f)
            ags = [str(a.get("id")) for a in (g.get("agents") or []) if isinstance(a, dict) and a.get("id")]
            out.append(types.SimpleNamespace(
                question_text=g.get("question", ""),
                answer_text=g.get("answer", ""),
                agent_names=ags,
            ))
        return out
    raise FileNotFoundError(f"Neither pt_path ({pt_path!r}) nor json_dir ({json_dir!r}) exists.")


def qid_md5(question_text: str) -> str:
    return hashlib.md5(question_text.encode("utf-8")).hexdigest()[:12]


def parse_agent_id(agent_id: str) -> Tuple[str, str]:
    m = re.match(r"^BACKBONE::(.+?)::AGENT::(.+)$", str(agent_id or ""))
    if m:
        return m.group(1), m.group(2)
    return "unknown", str(agent_id)


def load_cache(cache_path: str) -> Dict[str, str]:
    cache: Dict[str, str] = {}
    for cp in [p.strip() for p in str(cache_path or "").split(",") if p.strip()]:
        if not os.path.exists(cp):
            continue
        with open(cp, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    key = f"{rec['qid_md5']}::{rec['agent_id']}"
                    cache[key] = str(rec.get("answer", ""))
                except Exception:
                    continue
    return cache


def majority_vote(answers: Dict[str, str]) -> str:
    buckets: Dict[str, int] = defaultdict(int)
    raw_map: Dict[str, List[str]] = defaultdict(list)
    for ans in answers.values():
        if not isinstance(ans, str) or not ans.strip():
            continue
        key = canon_for_match(ans)
        if key in INVALID_ANSWERS:
            continue
        buckets[key] += 1
        raw_map[key].append(ans)
    if not buckets:
        return ""
    best_key = max(buckets.items(), key=lambda x: x[1])[0]
    return Counter(raw_map[best_key]).most_common(1)[0][0]


def evaluate_split(graphs: List[Any], cache: Dict[str, str]) -> Dict[str, Any]:
    per_agent_f1 = defaultdict(float)
    per_agent_em = defaultdict(float)
    agent_order: List[str] = []

    maj_f1_sum = 0.0
    maj_em_sum = 0.0
    oracle_f1_sum = 0.0
    oracle_em_sum = 0.0
    n_eval = 0

    health_total = Counter()
    health_missing = Counter()
    health_invalid = Counter()

    for data in graphs:
        q_text = getattr(data, "question_text", None)
        gold = getattr(data, "answer_text", None)
        if not isinstance(q_text, str) or not isinstance(gold, str):
            continue
        agent_names = [str(x) for x in (getattr(data, "agent_names", []) or [])]
        if not agent_names:
            continue
        if not agent_order:
            agent_order = list(agent_names)

        q_hash = qid_md5(q_text)
        ans_map: Dict[str, str] = {}
        q_best_f1 = 0.0
        q_best_em = 0.0

        for ag in agent_names:
            bb, _ = parse_agent_id(ag)
            health_total[bb] += 1
            ck = f"{q_hash}::{ag}"
            if ck not in cache:
                health_missing[bb] += 1
                ans = ""
            else:
                ans = cache[ck]
            if canon_for_match(ans) in INVALID_ANSWERS:
                health_invalid[bb] += 1

            ans_map[ag] = ans
            f1 = f1_score(ans, gold)
            em = float(exact_match(ans, gold))
            per_agent_f1[ag] += f1
            per_agent_em[ag] += em
            if f1 > q_best_f1:
                q_best_f1 = f1
            if em > q_best_em:
                q_best_em = em

        mv_pred = majority_vote(ans_map)
        maj_f1_sum += f1_score(mv_pred, gold)
        maj_em_sum += float(exact_match(mv_pred, gold))
        oracle_f1_sum += q_best_f1
        oracle_em_sum += q_best_em
        n_eval += 1

    denom = max(n_eval, 1)
    per_agent = {}
    for ag in agent_order:
        per_agent[ag] = {
            "F1": round(100.0 * per_agent_f1[ag] / denom, 2),
            "EM": round(100.0 * per_agent_em[ag] / denom, 2),
        }

    all_f1s = [v["F1"] for v in per_agent.values()]
    all_ems = [v["EM"] for v in per_agent.values()]
    raw_agents = [ag for ag in agent_order if parse_agent_id(ag)[1] == "raw"]

    best_llm_id = max(raw_agents, key=lambda ag: (per_agent[ag]["F1"], per_agent[ag]["EM"])) if raw_agents else None
    best_agent_id = max(agent_order, key=lambda ag: (per_agent[ag]["F1"], per_agent[ag]["EM"])) if agent_order else None

    health = {}
    for bb in sorted(health_total.keys()):
        tot = health_total[bb]
        inv = health_invalid[bb]
        mis = health_missing[bb]
        health[bb] = {
            "total": tot,
            "missing": mis,
            "invalid_or_empty": inv,
            "valid": tot - inv,
            "valid_pct": round(100.0 * (tot - inv) / max(tot, 1), 2),
        }

    return {
        "num_examples": n_eval,
        "average": {
            "F1": round(sum(all_f1s) / max(len(all_f1s), 1), 2),
            "EM": round(sum(all_ems) / max(len(all_ems), 1), 2),
        },
        "majority_vote": {
            "F1": round(100.0 * maj_f1_sum / denom, 2),
            "EM": round(100.0 * maj_em_sum / denom, 2),
        },
        "best_llm": {
            "agent_id": best_llm_id,
            "F1": per_agent[best_llm_id]["F1"] if best_llm_id else 0.0,
            "EM": per_agent[best_llm_id]["EM"] if best_llm_id else 0.0,
        },
        "best_agent": {
            "agent_id": best_agent_id,
            "F1": per_agent[best_agent_id]["F1"] if best_agent_id else 0.0,
            "EM": per_agent[best_agent_id]["EM"] if best_agent_id else 0.0,
        },
        "oracle": {
            "F1": round(100.0 * oracle_f1_sum / denom, 2),
            "EM": round(100.0 * oracle_em_sum / denom, 2),
        },
        "per_agent": per_agent,
        "cache_health": health,
    }


def load_router_runs(paths: List[str], split: str = "test") -> Dict[int, Dict[str, Any]]:
    expanded: List[str] = []
    for p in paths:
        matches = sorted(glob.glob(p))
        expanded.extend(matches if matches else ([p] if os.path.isfile(p) else []))

    by_k_f1: Dict[int, List[float]] = defaultdict(list)
    by_k_em: Dict[int, List[float]] = defaultdict(list)
    for fp in expanded:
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

    summary: Dict[int, Dict[str, Any]] = {}
    for k in sorted(by_k_f1.keys()):
        f1s = by_k_f1[k]
        ems = by_k_em[k]
        summary[k] = {
            "runs": len(f1s),
            "F1_mean": round(statistics.mean(f1s), 2),
            "F1_std": round(statistics.stdev(f1s), 2) if len(f1s) > 1 else 0.0,
            "EM_mean": round(statistics.mean(ems), 2),
            "EM_std": round(statistics.stdev(ems), 2) if len(ems) > 1 else 0.0,
        }
    return summary


def format_markdown(
    task: str,
    test_res: Dict[str, Any],
    val_selected: Optional[Dict[str, Any]],
    router_summary: Dict[int, Dict[str, Any]],
) -> str:
    lines: List[str] = []
    lines.append(f"# Baseline Summary — {task}")
    lines.append("")
    lines.append(f"- Test samples evaluated: **{test_res['num_examples']}**")
    lines.append("")

    # Table 2 style
    lines.append("## 1. Main Comparison (Table 2 Style)")
    lines.append("")
    lines.append("| Method | F1 (%) | EM (%) | Notes |")
    lines.append("| :--- | :---: | :---: | :--- |")
    lines.append(f"| Average (24 agents) | {test_res['average']['F1']:.2f} | {test_res['average']['EM']:.2f} | Mean of all 24 agents |")
    lines.append(f"| Majority Vote | {test_res['majority_vote']['F1']:.2f} | {test_res['majority_vote']['EM']:.2f} | Unweighted vote (invalid filtered) |")
    if val_selected:
        bl = val_selected["best_llm_on_test"]
        ba = val_selected["best_agent_on_test"]
        lines.append(f"| Best LLM (val-selected) | {bl['F1']:.2f} | {bl['EM']:.2f} | `{bl['agent_id']}` |")
        lines.append(f"| Best Agent (val-selected) | {ba['F1']:.2f} | {ba['EM']:.2f} | `{ba['agent_id']}` |")
    lines.append(f"| Best LLM (test-best raw) | {test_res['best_llm']['F1']:.2f} | {test_res['best_llm']['EM']:.2f} | `{test_res['best_llm']['agent_id']}` |")
    lines.append(f"| Best Agent (test-best) | {test_res['best_agent']['F1']:.2f} | {test_res['best_agent']['EM']:.2f} | `{test_res['best_agent']['agent_id']}` |")

    for k, label in [(24, "AgentRouter (K=24)"), (3, "AgentRouter (K=3)"), (5, "AgentRouter (K=5)"), (10, "AgentRouter (K=10)")]:
        if k in router_summary:
            r = router_summary[k]
            f1_str = f"{r['F1_mean']:.2f}±{r['F1_std']:.2f}" if r["runs"] > 1 else f"{r['F1_mean']:.2f}"
            em_str = f"{r['EM_mean']:.2f}±{r['EM_std']:.2f}" if r["runs"] > 1 else f"{r['EM_mean']:.2f}"
            lines.append(f"| **{label}** | **{f1_str}** | **{em_str}** | {r['runs']} run(s) |")

    if router_summary:
        best_k = max(router_summary.keys(), key=lambda kk: (router_summary[kk]["F1_mean"], router_summary[kk]["EM_mean"]))
        r = router_summary[best_k]
        f1_str = f"{r['F1_mean']:.2f}±{r['F1_std']:.2f}" if r["runs"] > 1 else f"{r['F1_mean']:.2f}"
        em_str = f"{r['EM_mean']:.2f}±{r['EM_std']:.2f}" if r["runs"] > 1 else f"{r['EM_mean']:.2f}"
        lines.append(f"| **AgentRouter (Best K={best_k})** | **{f1_str}** | **{em_str}** | Best K in 1..24 |")

    lines.append(f"| Oracle | {test_res['oracle']['F1']:.2f} | {test_res['oracle']['EM']:.2f} | Per-question upper bound |")
    lines.append("")

    # Cache health
    lines.append("## 2. Cache Health Check (Test Split)")
    lines.append("")
    lines.append("| Backbone | Valid / Total | Valid (%) | Missing | Empty / No answer |")
    lines.append("| :--- | :---: | :---: | :---: | :---: |")
    for bb, h in test_res["cache_health"].items():
        lines.append(f"| `{bb}` | {h['valid']} / {h['total']} | {h['valid_pct']:.2f}% | {h['missing']} | {h['invalid_or_empty']} |")
    lines.append("")

    # Table 5 & 6 style
    strats = ["raw", "cot", "sc", "react_reflect", "mad", "summary"]
    bbs = sorted({parse_agent_id(ag)[0] for ag in test_res["per_agent"].keys()})
    for sec_idx, metric in [(3, "F1"), (4, "EM")]:
        lines.append(f"## {sec_idx}. Per-Agent {metric} Matrix (%)")
        lines.append("")
        lines.append("| Backbone | " + " | ".join(strats) + " |")
        lines.append("| :--- | " + " | ".join([":---:"] * len(strats)) + " |")
        for bb in bbs:
            row = []
            for st in strats:
                ag_id = f"BACKBONE::{bb}::AGENT::{st}"
                val = test_res["per_agent"].get(ag_id, {}).get(metric, None)
                row.append(f"{val:.2f}" if val is not None else "-")
            lines.append(f"| `{bb}` | " + " | ".join(row) + " |")
        lines.append("")

    return "\n".join(lines)


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate baseline metrics and aggregate AgentRouter runs")
    p.add_argument("--task", type=str, default="hotpotqa")
    p.add_argument("--test_pt_path", type=str, default="")
    p.add_argument("--val_pt_path", type=str, default="")
    p.add_argument("--test_json_dir", type=str, default="", help="Alternative to --test_pt_path (no PyTorch needed)")
    p.add_argument("--val_json_dir", type=str, default="", help="Alternative to --val_pt_path (no PyTorch needed)")
    p.add_argument("--cache_path", type=str, required=True)
    p.add_argument("--router_results", type=str, nargs="*", default=[],
                   help="Paths or globs to eval_only_topk1_24_results.jsonl across seeds")
    p.add_argument("--out_dir", type=str, required=True)
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    cache = load_cache(args.cache_path)
    test_graphs = load_graphs_any(args.test_pt_path, args.test_json_dir)
    test_res = evaluate_split(test_graphs, cache)

    val_selected = None
    if (args.val_pt_path and os.path.exists(args.val_pt_path)) or (args.val_json_dir and os.path.isdir(args.val_json_dir)):
        val_graphs = load_graphs_any(args.val_pt_path, args.val_json_dir)
        val_res = evaluate_split(val_graphs, cache)
        val_best_llm = val_res["best_llm"]["agent_id"]
        val_best_agent = val_res["best_agent"]["agent_id"]
        val_selected = {
            "best_llm_on_test": {
                "agent_id": val_best_llm,
                **test_res["per_agent"].get(val_best_llm, {"F1": 0.0, "EM": 0.0}),
            },
            "best_agent_on_test": {
                "agent_id": val_best_agent,
                **test_res["per_agent"].get(val_best_agent, {"F1": 0.0, "EM": 0.0}),
            },
        }

    router_summary = load_router_runs(args.router_results, split="test") if args.router_results else {}

    report = {
        "task": args.task,
        "test_baselines": test_res,
        "val_selected_on_test": val_selected,
        "agentrouter_test_topk": {str(k): v for k, v in router_summary.items()},
    }

    json_out = os.path.join(args.out_dir, "baseline_summary.json")
    md_out = os.path.join(args.out_dir, "baseline_summary.md")
    with open(json_out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    md_text = format_markdown(args.task, test_res, val_selected, router_summary)
    with open(md_out, "w", encoding="utf-8") as f:
        f.write(md_text)

    print(md_text)
    print(f"\n[OK] Saved baseline summary -> {json_out} and {md_out}")


if __name__ == "__main__":
    main()
