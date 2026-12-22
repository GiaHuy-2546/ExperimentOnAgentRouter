#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Resource-Efficiency Analysis & Reporting CLI for AgentRouter (Task 1):
  --mode prune  : Run Val-Guided Cost-Utility Pool Pruning (24 -> 18, 12, 8, 6) and save JSON whitelists.
  --mode report : Aggregate multi-seed results across HotpotQA & NewsQA and generate:
                    - resource_efficiency_summary.md & .json
                    - table_resource_acl.tex (booktabs ACL Short Paper table)
                    - fig_pareto_resource.pdf & .png (2x2 Pareto: F1 vs Calls / Latency)
                    - fig_pool_pruning.pdf & .png (Pool 24/18/12/8/6 comparison)
                    - resource_case_studies.md (easy early-exit vs hard escalation examples)
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import statistics
import sys
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from agentrouter_train.routing_utils import (
    DEFAULT_GRAPH_LLM24_SEC,
    DEFAULT_GRAPH_ZEROLLM_SEC,
    agent_call_latency_sec,
    parse_backbone_costs,
    parse_strategy_costs,
    pool_vram_gb,
    query_latency_fraction,
    val_guided_cost_utility_prune,
)
from agentrouter_train.text_utils import f1_score


def _qid_md5(question_text: str) -> str:
    return hashlib.md5(question_text.encode("utf-8")).hexdigest()[:12]


def _load_cache(cache_spec: str) -> Dict[str, str]:
    cache: Dict[str, str] = {}
    for cp in [x.strip() for x in str(cache_spec or "").split(",") if x.strip()]:
        if not os.path.exists(cp):
            continue
        with open(cp, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                    key = f"{rec['qid_md5']}::{rec['agent_id']}"
                    cache[key] = str(rec.get("answer", "") or "")
                except Exception:
                    continue
    return cache


def _mean_std(vals: Sequence[float]) -> Tuple[float, float]:
    if not vals:
        return 0.0, 0.0
    if len(vals) == 1:
        return float(vals[0]), 0.0
    return float(statistics.mean(vals)), float(statistics.stdev(vals))


def _read_jsonl(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if not os.path.exists(path):
        return rows
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except Exception:
                continue
    return rows


# =====================================================================
# MODE 1: Val-Guided Cost-Utility Pool Pruning
# =====================================================================
def _extract_agent_names(g: Any) -> List[str]:
    """Extract ordered agent IDs from a PyG HeteroData graph (matches AgentTrainer._agent_list)."""
    names = getattr(g, "agent_names", None)
    if names:
        return [str(x) for x in names]
    try:
        node_names = getattr(g["agent"], "names", None)
        if node_names:
            return [str(x) for x in node_names]
    except Exception:
        pass
    return []


def run_prune(args) -> None:
    import torch

    os.makedirs(args.out_dir, exist_ok=True)
    raw_bb_costs = parse_backbone_costs(args.backbone_costs)
    strategy_mults = parse_strategy_costs(args.strategy_costs)
    use_strat = bool(args.use_strategy_cost)

    graphs = []
    for p in [x.strip() for x in args.val_pt_path.split(",") if x.strip()]:
        try:
            obj = torch.load(p, map_location="cpu", weights_only=False)
        except TypeError:
            obj = torch.load(p, map_location="cpu")
        if isinstance(obj, list):
            graphs.extend(obj)
        else:
            graphs.append(obj)

    if not graphs:
        raise RuntimeError(f"No validation graphs loaded from {args.val_pt_path}")

    cache = _load_cache(args.cache_path)
    agent_names: List[str] = _extract_agent_names(graphs[0])
    if not agent_names:
        raise RuntimeError("First validation graph has no agent_names / agent.names attribute.")

    val_per_q_f1: List[Dict[str, float]] = []
    for g in graphs:
        q_text = getattr(g, "question_text", None)
        gold = getattr(g, "answer_text", None)
        if not isinstance(q_text, str) or not isinstance(gold, str):
            continue
        q_md5 = _qid_md5(q_text)
        g_agents = _extract_agent_names(g) or agent_names
        row: Dict[str, float] = {}
        for ag in g_agents:
            ans = cache.get(f"{q_md5}::{ag}", "")
            row[ag] = f1_score(ans, gold)
        val_per_q_f1.append(row)

    if not val_per_q_f1:
        raise RuntimeError("No valid (question, gold) pairs found in validation graphs.")

    full_oracle = sum(max(r.values()) for r in val_per_q_f1) / len(val_per_q_f1)
    full_vram = pool_vram_gb(agent_names)
    sizes = [int(x.strip()) for x in args.sizes.split(",") if x.strip()]

    # Run greedy ordering once up to max requested size
    max_sz = min(max(sizes), len(agent_names))
    full_order, full_trace = val_guided_cost_utility_prune(
        val_per_q_f1,
        agent_names,
        target_size=max_sz,
        raw_bb_costs=raw_bb_costs,
        strategy_mults=strategy_mults,
        use_strategy_mult=use_strat,
        cost_exponent=float(args.cost_exponent),
    )

    summary_pools: List[Dict[str, Any]] = [{
        "pool_size": len(agent_names),
        "val_oracle_f1_pct": round(full_oracle * 100.0, 2),
        "oracle_drop_pct": 0.0,
        "pool_latency_frac": 1.0,
        "pool_vram_gb": full_vram,
        "whitelist_file": "",
        "agents": agent_names,
    }]

    for sz in sorted(sizes, reverse=True):
        if sz >= len(agent_names):
            continue
        picked = full_order[:sz]
        oracle_sz = sum(max(r.get(ag, 0.0) for ag in picked) for r in val_per_q_f1) / len(val_per_q_f1)
        lat_frac = query_latency_fraction(
            picked, agent_names, raw_bb_costs=raw_bb_costs,
            strategy_mults=strategy_mults, use_strategy_mult=use_strat,
        )
        vram_sz = pool_vram_gb(picked)
        out_file = os.path.join(args.out_dir, f"pruned_vg_{sz}.json")
        with open(out_file, "w", encoding="utf-8") as wf:
            json.dump(
                {
                    "task": args.task,
                    "method": "val_guided_cost_utility_prune",
                    "cost_exponent": float(args.cost_exponent),
                    "pool_size": sz,
                    "val_oracle_f1_pct": round(oracle_sz * 100.0, 2),
                    "pool_latency_frac": round(lat_frac, 4),
                    "pool_vram_gb": vram_sz,
                    "agents": picked,
                },
                wf,
                ensure_ascii=False,
                indent=2,
            )
        summary_pools.append({
            "pool_size": sz,
            "val_oracle_f1_pct": round(oracle_sz * 100.0, 2),
            "oracle_drop_pct": round((oracle_sz - full_oracle) * 100.0, 2),
            "pool_latency_frac": round(lat_frac, 4),
            "pool_vram_gb": vram_sz,
            "whitelist_file": out_file,
            "agents": picked,
        })
        print(
            f"[prune][{args.task}] size={sz:2d} | val_oracle={oracle_sz*100:.2f}% "
            f"(drop={(oracle_sz-full_oracle)*100:+.2f}) | lat={lat_frac*100:.1f}% "
            f"| vram={vram_sz:.1f}GB -> {out_file}"
        )

    rep_path = os.path.join(args.out_dir, "pruning_val_report.json")
    with open(rep_path, "w", encoding="utf-8") as rf:
        json.dump(
            {
                "task": args.task,
                "n_val": len(val_per_q_f1),
                "cost_exponent": float(args.cost_exponent),
                "pools": summary_pools,
                "trace": full_trace,
            },
            rf,
            ensure_ascii=False,
            indent=2,
        )
    print(f"[prune][{args.task}] Saved report -> {rep_path}")


# =====================================================================
# MODE 2: Aggregation, LaTeX Table, ACL Figures & Case Studies
# =====================================================================
def _agg_topk(exp_dir: str) -> Dict[int, Dict[str, Any]]:
    by_k: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for path in sorted(glob.glob(os.path.join(exp_dir, "seed_*", "eval_only_topk1_24_results.jsonl"))):
        for r in _read_jsonl(path):
            if r.get("split") == "test" and isinstance(r.get("topk"), int):
                by_k[int(r["topk"])].append(r)
    out: Dict[int, Dict[str, Any]] = {}
    for k, rows in sorted(by_k.items()):
        f1_m, f1_s = _mean_std([float(x["F1"]) * 100.0 for x in rows])
        em_m, em_s = _mean_std([float(x["EM"]) * 100.0 for x in rows])
        out[k] = {
            "topk": k,
            "F1_mean": round(f1_m, 2),
            "F1_std": round(f1_s, 2),
            "EM_mean": round(em_m, 2),
            "EM_std": round(em_s, 2),
            "avg_k": round(_mean_std([float(x.get("avg_k", k)) for x in rows])[0], 2),
            "avg_latency_frac": round(_mean_std([float(x.get("avg_latency_frac", 0.0)) for x in rows])[0], 4),
            "avg_latency_sec": round(_mean_std([float(x.get("avg_latency_sec", 0.0)) for x in rows])[0], 3),
            "avg_est_tokens": round(_mean_std([float(x.get("avg_est_tokens", 0.0)) for x in rows])[0], 1),
            "avg_total_llm_calls": round(_mean_std([float(x.get("avg_total_llm_calls", k)) for x in rows])[0], 2),
            "active_pool_size": int(rows[0].get("active_pool_size", 24)),
            "pool_vram_gb": float(rows[0].get("pool_vram_gb", 27.3)),
            "n_seeds": len(rows),
        }
    return out


def _agg_pareto(exp_dir: str) -> List[Dict[str, Any]]:
    by_p: Dict[float, List[Dict[str, Any]]] = defaultdict(list)
    for path in sorted(glob.glob(os.path.join(exp_dir, "seed_*", "eval_only_adaptive_pareto.jsonl"))):
        for r in _read_jsonl(path):
            if r.get("split") == "test":
                by_p[round(float(r["top_p"]), 2)].append(r)
    out: List[Dict[str, Any]] = []
    for tp, rows in sorted(by_p.items()):
        f1_m, f1_s = _mean_std([float(x["F1"]) * 100.0 for x in rows])
        em_m, em_s = _mean_std([float(x["EM"]) * 100.0 for x in rows])
        out.append({
            "top_p": tp,
            "F1_mean": round(f1_m, 2),
            "F1_std": round(f1_s, 2),
            "EM_mean": round(em_m, 2),
            "EM_std": round(em_s, 2),
            "avg_k": round(_mean_std([float(x.get("avg_k", 0.0)) for x in rows])[0], 2),
            "avg_unique_bb": round(_mean_std([float(x.get("avg_unique_bb", 0.0)) for x in rows])[0], 2),
            "avg_latency_frac": round(_mean_std([float(x.get("avg_latency_frac", 0.0)) for x in rows])[0], 4),
            "avg_latency_sec": round(_mean_std([float(x.get("avg_latency_sec", 0.0)) for x in rows])[0], 3),
            "avg_est_tokens": round(_mean_std([float(x.get("avg_est_tokens", 0.0)) for x in rows])[0], 1),
            "avg_total_llm_calls": round(_mean_std([float(x.get("avg_total_llm_calls", 0.0)) for x in rows])[0], 2),
            "active_pool_size": int(rows[0].get("active_pool_size", 24)),
            "pool_vram_gb": float(rows[0].get("pool_vram_gb", 27.3)),
            "n_seeds": len(rows),
        })
    return out


def _agg_resource_strategies(exp_dir: str) -> Dict[str, List[Dict[str, Any]]]:
    groups: Dict[Tuple[Any, ...], List[Dict[str, Any]]] = defaultdict(list)
    for path in sorted(glob.glob(os.path.join(exp_dir, "seed_*", "eval_only_resource_strategies.jsonl"))):
        for r in _read_jsonl(path):
            if r.get("split") != "test":
                continue
            st = str(r.get("strategy", ""))
            if st == "entropy_gated":
                key = (st, int(r["k_min"]), int(r["k_max"]), round(float(r["entropy_gamma"]), 2), round(float(r.get("cost_beta", 0.0)), 2))
            elif st == "early_exit_cascade":
                key = (st, int(r["k_init"]), int(r["k_max"]), round(float(r["agree_thresh"]), 2), round(float(r.get("cost_beta", 0.0)), 2))
            else:
                continue
            groups[key].append(r)

    result: Dict[str, List[Dict[str, Any]]] = {"entropy_gated": [], "early_exit_cascade": []}
    for key, rows in sorted(groups.items()):
        st = key[0]
        f1_m, f1_s = _mean_std([float(x["F1"]) * 100.0 for x in rows])
        em_m, em_s = _mean_std([float(x["EM"]) * 100.0 for x in rows])
        rec: Dict[str, Any] = {
            "strategy": st,
            "F1_mean": round(f1_m, 2),
            "F1_std": round(f1_s, 2),
            "EM_mean": round(em_m, 2),
            "EM_std": round(em_s, 2),
            "avg_k": round(_mean_std([float(x["avg_k"]) for x in rows])[0], 2),
            "avg_unique_bb": round(_mean_std([float(x.get("avg_unique_bb", 0.0)) for x in rows])[0], 2),
            "avg_latency_frac": round(_mean_std([float(x["avg_latency_frac"]) for x in rows])[0], 4),
            "avg_latency_sec": round(_mean_std([float(x["avg_latency_sec"]) for x in rows])[0], 3),
            "avg_est_tokens": round(_mean_std([float(x["avg_est_tokens"]) for x in rows])[0], 1),
            "avg_total_llm_calls": round(_mean_std([float(x["avg_total_llm_calls"]) for x in rows])[0], 2),
            "active_pool_size": int(rows[0].get("active_pool_size", 24)),
            "pool_vram_gb": float(rows[0].get("pool_vram_gb", 27.3)),
            "n_seeds": len(rows),
        }
        if st == "entropy_gated":
            rec.update({"k_min": key[1], "k_max": key[2], "entropy_gamma": key[3], "cost_beta": key[4]})
        else:
            rec.update({
                "k_init": key[1], "k_max": key[2], "agree_thresh": key[3], "cost_beta": key[4],
                "early_exit_rate": round(_mean_std([float(x.get("early_exit_rate", 0.0)) for x in rows])[0], 4),
            })
        result[st].append(rec)
    return result


def _load_s1_baseline(baseline_dir: str, task: str) -> Optional[Dict[str, Any]]:
    p = os.path.join(baseline_dir, f"{task}_baseline_summary.json")
    if not os.path.exists(p):
        return None
    with open(p, "r", encoding="utf-8") as f:
        d = json.load(f)
    kg_sec = float(DEFAULT_GRAPH_LLM24_SEC.get(task, DEFAULT_GRAPH_LLM24_SEC["default"]))
    raw_bb = parse_backbone_costs("")
    strat_mults = parse_strategy_costs("")
    all_roles = ["raw", "cot", "sc", "mad", "react_reflect", "summary"]
    all_qa_sec = sum(
        agent_call_latency_sec(
            f"BACKBONE::{bb}::AGENT::{role}",
            raw_bb,
            strategy_mults=strat_mults,
            use_strategy_mult=True,
        )
        for bb in raw_bb
        for role in all_roles
    )
    tb = d.get("test_baselines", {})
    r_k24 = d.get("agentrouter_test_topk", {}).get("24") or d.get("router", {}).get("K=24") or {}
    if not r_k24:
        return None
    raw_f1 = float(r_k24.get("F1_mean", r_k24.get("F1", 0.0)))
    raw_std = float(r_k24.get("F1_std", 0.0))
    raw_em = float(r_k24.get("EM_mean", r_k24.get("EM", 0.0)))
    scale = 100.0 if raw_f1 <= 1.0 else 1.0
    f1_val = raw_f1 * scale
    f1_std = raw_std * scale
    em_val = raw_em * scale
    return {
        "F1_mean": round(f1_val, 2),
        "F1_std": round(f1_std, 2),
        "EM_mean": round(em_val, 2),
        "total_calls": 48.0,
        "latency_sec": round(kg_sec + all_qa_sec, 2),
        "est_tokens": round(24 * 850 + 24 * 720, 0),
        "vram_gb": 27.3,
        "oracle_f1": round(float(tb.get("oracle", {}).get("F1", 0.0)), 2),
    }


def _best_point(points: Sequence[Dict[str, Any]], max_calls: Optional[float] = None) -> Optional[Dict[str, Any]]:
    cands = [p for p in points if (max_calls is None or float(p["avg_total_llm_calls"]) <= max_calls)]
    if not cands:
        return None
    return max(cands, key=lambda x: (x["F1_mean"], -x["avg_latency_sec"]))


def _pick_case_studies(task: str, runs_root: str) -> List[str]:
    candidates = [
        "R2a_pool18_no_gemma",
        "R1_mbr_f1",
        "R1_full24_zerollm",
    ]
    rows: List[Dict[str, Any]] = []
    chosen_exp = ""
    for exp in candidates:
        hits = sorted(glob.glob(os.path.join(runs_root, task, exp, "seed_*", "eval_only_cascade_predictions.jsonl")))
        if hits:
            rows = _read_jsonl(hits[0])
            chosen_exp = exp
            break
    if not rows:
        return []

    lines = [f"## {task.upper()} (source: `{chosen_exp}`)", ""]
    easy = [r for r in rows if r.get("exited_early") and int(r.get("k_used", 99)) == 2 and float(r.get("F1", 0)) >= 0.99]
    easy.sort(key=lambda r: float(r.get("latency_sec", 999)))
    if easy:
        ex = easy[0]
        lines += [
            "### Easy Query — Early Exit (`k=2`)",
            f"- **Question:** {ex.get('question', '')}",
            f"- **Gold:** `{ex.get('gold', '')}` | **Pred:** `{ex.get('final_pred', '')}` (`F1={ex.get('F1', 0):.2f}`)",
            f"- **Cost:** `k={ex.get('k_used')}` | `agree_ratio={ex.get('agree_ratio')}` | `latency={ex.get('latency_sec')}s` | `est_tokens={ex.get('est_tokens')}`",
            f"- **Agents called:** {', '.join(ex.get('selected_agents', []))}",
            "",
        ]

    hard = [r for r in rows if (not r.get("exited_early")) and int(r.get("k_used", 0)) >= 5 and float(r.get("F1", 0)) >= 0.8]
    hard.sort(key=lambda r: (-int(r.get("k_used", 0)), -float(r.get("F1", 0))))
    if hard:
        ex = hard[0]
        lines += [
            f"### Hard Query — Escalated (`k={ex.get('k_used')}`)",
            f"- **Question:** {ex.get('question', '')}",
            f"- **Gold:** `{ex.get('gold', '')}` | **Pred:** `{ex.get('final_pred', '')}` (`F1={ex.get('F1', 0):.2f}`)",
            f"- **Cost:** `k={ex.get('k_used')}` | `agree_ratio={ex.get('agree_ratio')}` | `latency={ex.get('latency_sec')}s` | `est_tokens={ex.get('est_tokens')}`",
            f"- **Selected answers:** " + "; ".join(f"`{k}` → `{v}`" for k, v in list(ex.get("selected_answers", {}).items())[:6]),
            "",
        ]
    return lines


def _pareto_frontier(pts: Sequence[Dict[str, Any]], xkey: str, ykey: str = "F1_mean") -> List[Dict[str, Any]]:
    """Return non-dominated upper-left Pareto frontier sorted by ascending `xkey`."""
    if not pts:
        return []
    pts_s = sorted(pts, key=lambda p: (float(p[xkey]), -float(p[ykey])))
    frontier: List[Dict[str, Any]] = []
    best_y = -1e18
    for p in pts_s:
        y = float(p[ykey])
        if y > best_y + 1e-9:
            frontier.append(p)
            best_y = y
    return frontier


def _plot_figures(all_data: Dict[str, Any], out_dir: str) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:
        print(f"[report][WARN] matplotlib unavailable ({e}); skipping figure rendering.")
        return

    tasks = list(all_data.keys())
    if not tasks:
        return

    # 1) 2x2 Pareto Figure: F1 vs Total LLM Calls & F1 vs Real Latency (s/query)
    n_t = len(tasks)
    fig, axes = plt.subplots(n_t, 2, figsize=(11.5, 4.0 * n_t), dpi=200, squeeze=False)
    for r_idx, task in enumerate(tasks):
        td = all_data[task]
        ax_calls, ax_lat = axes[r_idx, 0], axes[r_idx, 1]
        base_ref = td.get("baseline_s1")
        r1 = td["experiments"].get("R1_mbr_f1") or td["experiments"].get("R1_full24_zerollm")
        r2a = td["experiments"].get("R2a_pool18_no_gemma")
        r2c = td["experiments"].get("R2c_pool6_fast3x2")
        r2e = td["experiments"].get("R2e_pool8_val_guided")

        def _plot_series(ax, pts, xkey, label, marker, ls="-", color=None, frontier_only=False):
            if not pts:
                return
            if frontier_only:
                ax.scatter([p[xkey] for p in pts], [p["F1_mean"] for p in pts],
                           s=16, alpha=0.25, color=color, marker=marker, zorder=2)
                pts_s = _pareto_frontier(pts, xkey)
            else:
                pts_s = sorted(pts, key=lambda x: x[xkey])
            xs = [p[xkey] for p in pts_s]
            ys = [p["F1_mean"] for p in pts_s]
            ax.plot(xs, ys, marker=marker, linestyle=ls, linewidth=1.9, markersize=5.0, label=label, color=color, zorder=4)

        if r1:
            fk = [v for k, v in sorted(r1["topk"].items()) if k in (1, 2, 3, 5, 8, 10, 15, 24)]
            _plot_series(ax_calls, fk, "avg_total_llm_calls", "Fixed Top-K (0-LLM)", "o", "--", "#7f8c8d")
            _plot_series(ax_lat, fk, "avg_latency_sec", "Fixed Top-K (0-LLM)", "o", "--", "#7f8c8d")
            _plot_series(ax_calls, r1["pareto"], "avg_total_llm_calls", "Adaptive Top-p (24 pool)", "s", "-", "#2980b9")
            _plot_series(ax_lat, r1["pareto"], "avg_latency_sec", "Adaptive Top-p (24 pool)", "s", "-", "#2980b9")
            _plot_series(ax_calls, r1["resource"].get("entropy_gated", []), "avg_total_llm_calls", "Entropy-Gated (24 pool)", "^", "-.", "#8e44ad")
            _plot_series(ax_lat, r1["resource"].get("entropy_gated", []), "avg_latency_sec", "Entropy-Gated (24 pool)", "^", "-.", "#8e44ad")
            cas = [p for p in r1["resource"].get("early_exit_cascade", []) if abs(p["cost_beta"] - 0.8) < 1e-6 or p["cost_beta"] == 0.0]
            _plot_series(ax_calls, cas, "avg_total_llm_calls", "Early-Exit Cascade (24 pool, Pareto)", "D", "-", "#e67e22", frontier_only=True)
            _plot_series(ax_lat, cas, "avg_latency_sec", "Early-Exit Cascade (24 pool, Pareto)", "D", "-", "#e67e22", frontier_only=True)
        if r2a:
            cas18 = r2a["resource"].get("early_exit_cascade", [])
            _plot_series(ax_calls, cas18, "avg_total_llm_calls", "Pruned-18 + Cascade (Pareto)", "*", "-", "#27ae60", frontier_only=True)
            _plot_series(ax_lat, cas18, "avg_latency_sec", "Pruned-18 + Cascade (Pareto)", "*", "-", "#27ae60", frontier_only=True)
        if r2c:
            cas6 = r2c["resource"].get("early_exit_cascade", [])
            _plot_series(ax_calls, cas6, "avg_total_llm_calls", "Pruned-6 + Cascade (Pareto)", "P", "-", "#16a085", frontier_only=True)
            _plot_series(ax_lat, cas6, "avg_latency_sec", "Pruned-6 + Cascade (Pareto)", "P", "-", "#16a085", frontier_only=True)
        if r2e:
            best_vg8 = _best_point(r2e["resource"].get("early_exit_cascade", []))
            if best_vg8:
                ax_calls.scatter([best_vg8["avg_total_llm_calls"]], [best_vg8["F1_mean"]], s=70, color="#d35400", marker="v", zorder=5, label="VG-Pool-8 + Cascade (best)")
                ax_lat.scatter([best_vg8["avg_latency_sec"]], [best_vg8["F1_mean"]], s=70, color="#d35400", marker="v", zorder=5, label="VG-Pool-8 + Cascade (best)")
        if base_ref:
            ax_calls.scatter([base_ref["total_calls"]], [base_ref["F1_mean"]], s=95, color="#c0392b", marker="X", zorder=6, label="Baseline (48 calls)")
            ax_lat.scatter([base_ref["latency_sec"]], [base_ref["F1_mean"]], s=95, color="#c0392b", marker="X", zorder=6, label="Baseline (48 calls)")

        ax_calls.set_title(f"{task.upper()} — F1 vs Total LLM Calls/Query", fontsize=10, fontweight="bold")
        ax_calls.set_xlabel("Total LLM Calls / Query (Graph + QA)", fontsize=9)
        ax_calls.set_ylabel("Test F1 (%)", fontsize=9)
        ax_calls.grid(True, linestyle="--", alpha=0.35)
        ax_calls.legend(fontsize=7.5, loc="lower right")

        ax_lat.set_title(f"{task.upper()} — F1 vs Est. Real Latency (s/query)", fontsize=10, fontweight="bold")
        ax_lat.set_xlabel("End-to-End Latency (s/query, Kaggle T4x2)", fontsize=9)
        ax_lat.set_ylabel("Test F1 (%)", fontsize=9)
        ax_lat.grid(True, linestyle="--", alpha=0.35)
        ax_lat.legend(fontsize=7.5, loc="lower right")

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_pareto_resource.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(out_dir, "fig_pareto_resource.png"), bbox_inches="tight")
    plt.close(fig)

    # 2) Pool Pruning Comparison Figure
    pool_specs = [
        ("R1_mbr_f1", "Pool-24\n(Full)"),
        ("R2a_pool18_no_gemma", "Pool-18\n(No Gemma)"),
        ("R2b_pool12_fast3x4", "Pool-12\n(3x4 Fast)"),
        ("R2d_pool12_val_guided", "Pool-12\n(VG-Prune)"),
        ("R2e_pool8_val_guided", "Pool-8\n(VG-Prune)"),
        ("R2c_pool6_fast3x2", "Pool-6\n(3x2 Min)"),
    ]
    fig2, axes2 = plt.subplots(1, n_t, figsize=(6.2 * n_t, 3.8), dpi=200, squeeze=False)
    for idx, task in enumerate(tasks):
        ax = axes2[0, idx]
        exps = all_data[task]["experiments"]
        labels, f1s, lats, vrams = [], [], [], []
        for eid, lbl in pool_specs:
            ed = exps.get(eid)
            if not ed or not ed["topk"]:
                continue
            max_k = max(ed["topk"].keys())
            pt = ed["topk"][max_k]
            labels.append(lbl)
            f1s.append(pt["F1_mean"])
            lats.append(pt["avg_latency_sec"])
            vrams.append(pt["pool_vram_gb"])
        if not labels:
            continue
        xs = list(range(len(labels)))
        bars = ax.bar(xs, f1s, width=0.55, color="#3498db", alpha=0.88, label="Test F1 (%, full pool)")
        ax.set_ylim(0, max(f1s) * 1.22)
        for b, v, vr in zip(bars, f1s, vrams):
            ax.text(b.get_x() + b.get_width() / 2.0, v + max(f1s) * 0.015, f"{v:.1f}\n({vr:.0f}GB)", ha="center", va="bottom", fontsize=7.2)
        ax.set_xticks(xs)
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_ylabel("Test F1 (%)", fontsize=9, color="#1f618d")
        ax.set_title(f"{task.upper()} — Pool Pruning: Accuracy vs Latency & VRAM", fontsize=9.8, fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.35)

        ax_r = ax.twinx()
        ax_r.set_ylim(0, max(lats) * 1.15)
        ax_r.plot(xs, lats, color="#e74c3c", marker="o", linewidth=2.0, label="Pool Latency (s/q)")
        ax_r.set_ylabel("Full-Pool Latency (s/q)", fontsize=9, color="#922b21")
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax_r.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, fontsize=7.5, loc="lower left")

    fig2.tight_layout()
    fig2.savefig(os.path.join(out_dir, "fig_pool_pruning.pdf"), bbox_inches="tight")
    fig2.savefig(os.path.join(out_dir, "fig_pool_pruning.png"), bbox_inches="tight")
    plt.close(fig2)
    print(f"[report] Saved figures -> {out_dir}/fig_pareto_resource.pdf & fig_pool_pruning.pdf")


def run_report(args) -> None:
    os.makedirs(args.out_dir, exist_ok=True)
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    all_data: Dict[str, Any] = {}

    md_lines = [
        "# Resource-Efficient AgentRouter Report (Task 1)",
        "",
        f"- **Runs root:** `{args.runs_root}`",
        f"- **Tasks:** {', '.join(tasks)}",
        "",
    ]
    tex_rows: List[str] = []
    case_lines: List[str] = ["# Resource-Efficiency Case Studies (Early-Exit vs Escalation)", ""]

    for task in tasks:
        task_dir = os.path.join(args.runs_root, task)
        exp_names = sorted(d for d in os.listdir(task_dir) if os.path.isdir(os.path.join(task_dir, d))) if os.path.isdir(task_dir) else []
        exps: Dict[str, Any] = {}
        for en in exp_names:
            ed = os.path.join(task_dir, en)
            exps[en] = {
                "topk": _agg_topk(ed),
                "pareto": _agg_pareto(ed),
                "resource": _agg_resource_strategies(ed),
            }
        base_ref = _load_s1_baseline(args.baseline_dir, task)
        all_data[task] = {"baseline_s1": base_ref, "experiments": exps}

        md_lines += [f"## {task.upper()}", ""]
        md_lines += [
            "| Tier / Method | F1 (%) | EM (%) | Calls/q | Latency (s/q) | Est. Tokens | VRAM (GB) | Savings vs Baseline |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        base_calls = base_ref["total_calls"] if base_ref else 48.0
        base_lat = base_ref["latency_sec"] if base_ref else 1.0

        def _row(label: str, f1: float, f1_s: float, em: float, calls: float, lat_s: float, tok: float, vram: float, tex_tag: str = ""):
            c_sav = (1.0 - calls / max(base_calls, 1e-9)) * 100.0
            l_sav = (1.0 - lat_s / max(base_lat, 1e-9)) * 100.0
            f1_str = f"{f1:.2f}±{f1_s:.2f}" if f1_s > 0 else f"{f1:.2f}"
            md_lines.append(
                f"| {label} | {f1_str} | {em:.2f} | {calls:.2f} | {lat_s:.2f} | {tok:.0f} | {vram:.1f} | {c_sav:.0f}% calls / {l_sav:.0f}% lat |"
            )
            if tex_tag:
                tex_rows.append(
                    f"{task.upper()} & {tex_tag} & {f1:.2f} & {em:.2f} & {calls:.1f} & {lat_s:.2f} & {tok:.0f} & {vram:.1f} & -{c_sav:.0f}\\% \\\\"
                )

        if base_ref:
            _row("Baseline S1 (48-call, 4 BB)", base_ref["F1_mean"], base_ref["F1_std"], base_ref["EM_mean"],
                 base_ref["total_calls"], base_ref["latency_sec"], base_ref["est_tokens"], base_ref["vram_gb"], "Baseline (48-call)")
        if "R0_kg_llm24" in exps and 24 in exps["R0_kg_llm24"]["topk"]:
            p = exps["R0_kg_llm24"]["topk"][24]
            _row("T2-Ref: KG-LLM-24 (K=24)", p["F1_mean"], p["F1_std"], p["EM_mean"],
                 p["avg_total_llm_calls"], p["avg_latency_sec"], p["avg_est_tokens"], p["pool_vram_gb"], "KG-LLM-24 (K=24)")
        r1 = exps.get("R1_mbr_f1") or exps.get("R1_full24_zerollm")
        if r1 and 24 in r1["topk"]:
            p = r1["topk"][24]
            _row("T2: KG-ZeroLLM (K=24)", p["F1_mean"], p["F1_std"], p["EM_mean"],
                 p["avg_total_llm_calls"], p["avg_latency_sec"], p["avg_est_tokens"], p["pool_vram_gb"], "KG-ZeroLLM (K=24)")
            bp = _best_point(r1["pareto"])
            if bp:
                _row(f"T4a: 24-Pool + Adaptive Top-p (p={bp['top_p']:.2f})", bp["F1_mean"], bp["F1_std"], bp["EM_mean"],
                     bp["avg_total_llm_calls"], bp["avg_latency_sec"], bp["avg_est_tokens"], bp["pool_vram_gb"], "Adaptive Top-$p$ (24)")
            be = _best_point(r1["resource"].get("entropy_gated", []))
            if be:
                _row("T4b: 24-Pool + Entropy-Gated", be["F1_mean"], be["F1_std"], be["EM_mean"],
                     be["avg_total_llm_calls"], be["avg_latency_sec"], be["avg_est_tokens"], be["pool_vram_gb"], "Entropy-Gated (24)")
            bc = _best_point(r1["resource"].get("early_exit_cascade", []))
            if bc:
                _row("T4c: 24-Pool + Early-Exit Cascade", bc["F1_mean"], bc["F1_std"], bc["EM_mean"],
                     bc["avg_total_llm_calls"], bc["avg_latency_sec"], bc["avg_est_tokens"], bc["pool_vram_gb"], "Cascade (24)")

        for eid, lbl, ttag in [
            ("R2a_pool18_no_gemma", "T3a: Pool-18 (No Gemma2) + Best Cascade", "Pruned-18 + Cascade"),
            ("R2b_pool12_fast3x4", "T3b: Pool-12 (3×4 Fast) + Best Cascade", "Pruned-12 + Cascade"),
            ("R2d_pool12_val_guided", "T3c: Pool-12 (Val-Guided) + Best Cascade", "VG-Pruned-12 + Cascade"),
            ("R2e_pool8_val_guided", "T3d: Pool-8 (Val-Guided) + Best Cascade", "VG-Pruned-8 + Cascade"),
            ("R2c_pool6_fast3x2", "T3e: Pool-6 (3×2 Minimal) + Best Cascade", "Pruned-6 + Cascade"),
        ]:
            ed = exps.get(eid)
            if not ed:
                continue
            bc = _best_point(ed["resource"].get("early_exit_cascade", []))
            if bc:
                _row(lbl, bc["F1_mean"], bc["F1_std"], bc["EM_mean"],
                     bc["avg_total_llm_calls"], bc["avg_latency_sec"], bc["avg_est_tokens"], bc["pool_vram_gb"], ttag)
            elif ed["topk"]:
                mk = max(ed["topk"].keys())
                p = ed["topk"][mk]
                _row(lbl.replace("+ Best Cascade", f"(K={mk})"), p["F1_mean"], p["F1_std"], p["EM_mean"],
                     p["avg_total_llm_calls"], p["avg_latency_sec"], p["avg_est_tokens"], p["pool_vram_gb"], ttag)

        # Cost sweep table if present
        cs_names = [en for en in exp_names if en.startswith("R3_cost_")]
        if cs_names:
            md_lines += ["", f"### {task.upper()} Cost-Aware Sweep (`lambda_cost × cost_beta`)", "",
                         "| Experiment | Best Adaptive F1 (%) | Avg #Ag | Lat (s/q) | Best Cascade F1 (%) | Cascade Avg #Ag | Cascade Lat (s/q) |",
                         "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |"]
            for cn in cs_names:
                ed = exps[cn]
                bp = _best_point(ed["pareto"])
                bc = _best_point(ed["resource"].get("early_exit_cascade", []))
                bp_s = f"{bp['F1_mean']:.2f} | {bp['avg_k']:.2f} | {bp['avg_latency_sec']:.2f}" if bp else "- | - | -"
                bc_s = f"{bc['F1_mean']:.2f} | {bc['avg_k']:.2f} | {bc['avg_latency_sec']:.2f}" if bc else "- | - | -"
                md_lines.append(f"| `{cn}` | {bp_s} | {bc_s} |")

        md_lines.append("")
        case_lines.extend(_pick_case_studies(task, args.runs_root))

    summary_md = "\n".join(md_lines)
    md_path = os.path.join(args.out_dir, "resource_efficiency_summary.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(summary_md)

    json_path = os.path.join(args.out_dir, "resource_efficiency_summary.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(all_data, f, ensure_ascii=False, indent=2)

    tex_path = os.path.join(args.out_dir, "table_resource_acl.tex")
    tex_lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{llccccccc}",
        r"\toprule",
        r"Dataset & Method & F1 (\%) & EM (\%) & Calls/q & Lat. (s/q) & Tokens/q & VRAM (GB) & $\Delta$Calls \\",
        r"\midrule",
        *tex_rows,
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{Resource-efficiency compression ladder across HotpotQA and NewsQA (Kaggle T4$\times$2, 3-seed mean).}",
        r"\label{tab:resource_efficiency}",
        r"\end{table*}",
    ]
    with open(tex_path, "w", encoding="utf-8") as f:
        f.write("\n".join(tex_lines) + "\n")

    cs_path = os.path.join(args.out_dir, "resource_case_studies.md")
    with open(cs_path, "w", encoding="utf-8") as f:
        f.write("\n".join(case_lines) + "\n")

    _plot_figures(all_data, args.out_dir)
    print(f"[report] Wrote:\n  - {md_path}\n  - {json_path}\n  - {tex_path}\n  - {cs_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["prune", "report"], required=True)
    # prune args
    parser.add_argument("--task", type=str, default="hotpotqa")
    parser.add_argument("--val_pt_path", type=str, default="")
    parser.add_argument("--cache_path", type=str, default="")
    parser.add_argument("--sizes", type=str, default="18,12,8,6")
    parser.add_argument("--cost_exponent", type=float, default=0.5)
    parser.add_argument("--use_strategy_cost", type=int, default=1)
    parser.add_argument("--backbone_costs", type=str, default="")
    parser.add_argument("--strategy_costs", type=str, default="")
    # report args
    parser.add_argument("--runs_root", type=str, default="runs/res_eff")
    parser.add_argument("--tasks", type=str, default="hotpotqa,newsqa")
    parser.add_argument("--baseline_dir", type=str, default="results/baseline_s1")
    parser.add_argument("--out_dir", type=str, default="results/resource_efficiency")
    args = parser.parse_args()

    if args.mode == "prune":
        run_prune(args)
    else:
        run_report(args)


if __name__ == "__main__":
    main()
