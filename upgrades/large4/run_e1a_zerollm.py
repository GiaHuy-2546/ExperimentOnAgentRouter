# -*- coding: utf-8 -*-
"""
Kaggle GPU T4 #1 — Axis 1: Gói E1a — Clean Isolation of Zero-LLM KG vs 24-call KG-LLM.

Directly compares:
  - `SPECS["original_fixed"]` (24-call LLM `kg_links.parquet`, `id_only` embedding, `fix_edge_order=True`)
  - `SPECS["formula_fixed"]`  (0-call formula edges, exact same `id_only` embedding, `fix_edge_order=True`)

Same folds (`folds.csv`), same 3 seeds (`42, 43, 44`), same hyperparameters.
Reports K=24, K=5, K=10 F1, EM, paired cluster bootstrap 95% CI, and ViMQA `Non-Yes/No`.

Usage:
  python upgrades/large4/run_e1a_zerollm.py --out <out_dir> [--limit 0] [--seeds 3] [--batch 8]
"""
from __future__ import annotations

import argparse
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import pyarrow  # noqa: F401  (import before torch)
import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
for _p in (str(REPO / "upgrades"), str(REPO / "improved"), str(REPO / "improved" / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import benchmark_paper_vs_improved as bp  # noqa: E402
from agentrouter_train.fast_router import AnswerTable, GraphBank, RouterGroup, SPECS, split_fold  # noqa: E402
from agentrouter_train.routing_utils import INVALID_VOTE_ANSWERS  # noqa: E402
from agentrouter_train.text_utils import canon_for_match, exact_match, f1_score  # noqa: E402
from graph_build.agents import ReplayLinkConnector, STRATEGY_TEMPLATES, expand_agents  # noqa: E402
from graph_build.builders import build_graph_qa  # noqa: E402
from graph_build.pyg_utils import embed_nodes, to_hetero  # noqa: E402
from large4.common import TASKS, boot_ci, detect_yesno, fmt_ci, pct, write_json  # noqa: E402

T0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.time() - T0:6.1f}s] {msg}", flush=True)


def _vote_per_q(probs: np.ndarray, answers: Dict[str, List[str]], agent_ids: Sequence[str], golds: Sequence[str], k: int = 24) -> Tuple[np.ndarray, np.ndarray]:
    n = len(golds)
    f1s = np.zeros(n, dtype=np.float64)
    ems = np.zeros(n, dtype=np.float64)
    for i in range(n):
        p = probs[i]
        order = sorted(range(len(agent_ids)), key=lambda j: (-float(p[j]), j))[: min(k, len(agent_ids))]
        buckets: Dict[str, float] = defaultdict(float)
        raw_c: Dict[str, Counter] = defaultdict(Counter)
        for j in order:
            ans = answers[agent_ids[j]][i].strip()
            key = canon_for_match(ans)
            if not key or key in INVALID_VOTE_ANSWERS:
                continue
            buckets[key] += max(float(p[j]), 1e-9)
            raw_c[key][ans] += 1
        pred = raw_c[max(buckets, key=buckets.get)].most_common(1)[0][0] if buckets else ""
        f1s[i] = f1_score(pred, golds[i])
        ems[i] = float(exact_match(pred, golds[i]))
    return f1s, ems


def _build_pair_banks(td: Dict[str, Any], device: torch.device) -> Tuple[GraphBank, GraphBank]:
    agents = expand_agents(bp.PAPER_BACKBONES, STRATEGY_TEMPLATES)
    orig_g, form_g = [], []
    for row in td["df"].itertuples(index=False):
        qid = str(row.qid)
        question = str(row.question or "")
        reading = str(getattr(row, "reading", "") or getattr(row, "context", "") or "")
        pre = bp.fast_extract_entities_and_edges(reading)
        sample = {"id": qid, "question": question, "context": reading, "answer": ""}

        # original_fixed: 24-call LLM kg_links, id_only, no bidirectional REL
        conn = ReplayLinkConnector(td["links_by_qid"].get(qid, {}))
        g_llm = build_graph_qa(sample, None, None, agents, conn, preextracted=pre, kg_mode="llm", fix_kg_llm=False, bidirectional_rel=False, sem_qref=False)
        pyg_llm = to_hetero(g_llm, embed_nodes(None, g_llm, dim_hash=64, embed_mode="id_only"), include_struct_feat=False, add_bidirectional_rel=False)
        pyg_llm.qid = qid
        orig_g.append(pyg_llm)

        # formula_fixed: 0-call formula edges, exact same id_only, no bidirectional REL
        g_f = build_graph_qa(sample, None, None, agents, None, preextracted=pre, kg_mode="zero_llm", fix_kg_llm=False, bidirectional_rel=False, sem_qref=False)
        pyg_f = to_hetero(g_f, embed_nodes(None, g_f, dim_hash=64, embed_mode="id_only"), include_struct_feat=False, add_bidirectional_rel=False)
        pyg_f.qid = qid
        form_g.append(pyg_f)

    return GraphBank(orig_g, device), GraphBank(form_g, device)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=str(REPO))
    ap.add_argument("--out", required=True)
    ap.add_argument("--tasks", default=",".join(TASKS))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--batch", type=int, default=8)
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    repo_root = Path(args.repo)
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]

    bp.REPO = repo_root
    bp.BACKBONE_ORDER = bp.PAPER_BACKBONE_ORDER
    bp.ACTIVE_BACKBONES = list(bp.PAPER_BACKBONES)
    bp.ACTIVE_ANS_ROOT = repo_root / "data" / "llm_answers" / "paper_models" / "validation"
    bp.ACTIVE_BATCH = max(1, int(args.batch))

    seeds = tuple(42 + i for i in range(args.seeds))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"E1a Zero-LLM KG isolation on device={device}, seeds={seeds}, limit={args.limit}")

    results: Dict[str, Any] = {"meta": {"device": str(device), "seeds": list(seeds), "limit": args.limit}, "tasks": {}}

    for task in tasks:
        td = bp.load_task_data(task)
        if args.limit and args.limit > 0:
            lim = args.limit
            td["df"] = td["df"].iloc[:lim].reset_index(drop=True)
            td["qids"] = td["qids"][:lim]
            td["golds"] = td["golds"][:lim]
            td["groups"] = td["groups"][:lim]
            td["folds"] = td["folds"][:lim]
            td["answers_24"] = {k: v[:lim] for k, v in td["answers_24"].items()}

        is_yn = np.array([detect_yesno(str(q or ""), task) for q in td["df"]["question"].tolist()], dtype=bool)
        log(f"[{task}] building paired banks (n={len(td['golds'])}) ...")
        bank_orig, bank_form = _build_pair_banks(td, device)

        log(f"[{task}] training original_fixed ...")
        p_orig, _ = bp.run_cv_router("original_fixed", bank_orig, td, device, hid_dim=256, num_layers=2, seeds=seeds)
        log(f"[{task}] training formula_fixed ...")
        p_form, _ = bp.run_cv_router("formula_fixed", bank_form, td, device, hid_dim=256, num_layers=2, seeds=seeds)

        t_res: Dict[str, Any] = {"n": len(td["golds"]), "k_results": {}}
        for k in (24, 10, 5):
            o_f1s, o_ems, f_f1s, f_ems = [], [], [], []
            for si in range(len(seeds)):
                a1, a2 = _vote_per_q(p_orig[si], td["answers_24"], td["agent_ids_24"], td["golds"], k=k)
                b1, b2 = _vote_per_q(p_form[si], td["answers_24"], td["agent_ids_24"], td["golds"], k=k)
                o_f1s.append(a1); o_ems.append(a2)
                f_f1s.append(b1); f_ems.append(b2)
            o_f1_m = np.mean(o_f1s, axis=0)
            o_em_m = np.mean(o_ems, axis=0)
            f_f1_m = np.mean(f_f1s, axis=0)
            f_em_m = np.mean(f_ems, axis=0)
            ci = boot_ci(f_f1_m - o_f1_m, td["groups"])
            entry: Dict[str, Any] = {
                "original_fixed": {"f1": pct(o_f1_m), "em": pct(o_em_m)},
                "formula_fixed": {"f1": pct(f_f1_m), "em": pct(f_em_m)},
                "formula_minus_original_ci": ci,
                "ci_contains_zero": bool(ci[1] <= 0.0 <= ci[2]),
            }
            if task == "vimqa" and (~is_yn).any():
                mn = ~is_yn
                gn = [g for g, keep in zip(td["groups"], mn) if keep]
                entry["non_yesno"] = {
                    "original_fixed_f1": pct(o_f1_m[mn]),
                    "formula_fixed_f1": pct(f_f1_m[mn]),
                    "diff_ci": boot_ci((f_f1_m - o_f1_m)[mn], gn),
                }
            t_res["k_results"][f"K={k}"] = entry
        results["tasks"][task] = t_res
        write_json(results, out_dir / "e1a_zerollm_results.json")

    L = ["# Large-4 Axis 1 — E1a: Zero-LLM KG Isolation (`formula_fixed` vs `original_fixed`)", "", "| Dataset | Top-K | original_fixed F1 | formula_fixed F1 | Δ (95% CI) | CI∋0? | ViMQA Non-Y/N Δ |", "| :-- | :-: | --: | --: | :-- | :-: | :-- |"]
    for task, tv in results["tasks"].items():
        for kk, kv in tv["k_results"].items():
            nyn = fmt_ci(kv["non_yesno"]["diff_ci"]) if "non_yesno" in kv else "-"
            L.append(f"| {task} | {kk} | {kv['original_fixed']['f1']} | {kv['formula_fixed']['f1']} | {fmt_ci(kv['formula_minus_original_ci'])} | {kv['ci_contains_zero']} | {nyn} |")
    (out_dir / "e1a_zerollm_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    log("DONE E1a")


if __name__ == "__main__":
    main()
