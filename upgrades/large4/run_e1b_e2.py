# -*- coding: utf-8 -*-
"""
Kaggle CPU #1 — Axis 1: E1b (Mixtral Pruning & Best-Prompt Nested CV) + E2 (E2a Scorer, E2b Stopping Pareto, E2c +Qwen3.5-9B).

Usage:
  python upgrades/large4/run_e1b_e2.py --out <out_dir> [--telemetry <telemetry_large4.json>] [--limit 0] [--seeds 3]
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
if str(REPO / "upgrades") not in sys.path:
    sys.path.insert(0, str(REPO / "upgrades"))
if str(REPO / "improved") not in sys.path:
    sys.path.insert(0, str(REPO / "improved"))

from large4.common import (  # noqa: E402
    LARGE4_BACKBONES,
    TASKS,
    VLLM3_BACKBONES,
    agent_id,
    boot_ci,
    fmt_ci,
    load_task_bundle,
    majority_vote_pick,
    mbr_pick,
    pct,
    score_arrays,
    summarize_scores,
    write_json,
)
from large4.scorers import build_candidate_dataset, cross_validate_scorer, eval_chosen_seeds  # noqa: E402
from agentrouter_train.routing_utils import load_backbone_latencies, parse_backbone_role  # noqa: E402
from agentrouter_train.text_utils import exact_match, f1_score  # noqa: E402
from two_agent_lib.action_router import (  # noqa: E402
    ASK,
    STOP,
    ActionRouter,
    Actions,
    Item,
    RulePolicy,
    StateReader,
    build_table,
    fit_final_scorer,
    run_policy,
)
from two_agent_lib.kg_diagnostics import NONE  # noqa: E402

T0 = time.time()
PRICES = (0.0, 0.002, 0.005, 0.01, 0.02, 0.04)
CASCADE_TAUS = (0.3, 0.5, 0.7, 0.85, 0.99)
CONF_GATES = (0.0, 0.05, 0.1, 0.15, 0.25, 0.4, 0.6)


def log(msg: str) -> None:
    print(f"[{time.time() - T0:6.1f}s] {msg}", flush=True)


class NoKG:
    usable = False

    def features(self, ranked):
        return [0.0]

    def geometry(self, a, b):
        return NONE


def _f1_matrix(bundle: Dict[str, Any], agents: Sequence[str]) -> np.ndarray:
    golds = bundle["golds"]
    mat = bundle["matrix"]
    return np.array([[f1_score(mat[a][i], golds[i]) for a in agents] for i in range(bundle["n"])], dtype=np.float64)


def _em_matrix(bundle: Dict[str, Any], agents: Sequence[str]) -> np.ndarray:
    golds = bundle["golds"]
    mat = bundle["matrix"]
    return np.array([[float(exact_match(mat[a][i], golds[i])) for a in agents] for i in range(bundle["n"])], dtype=np.float64)


def _best_single_oof(bundle: Dict[str, Any], agents: Sequence[str]) -> Tuple[np.ndarray, np.ndarray, str]:
    folds = bundle["folds"]
    f1m = _f1_matrix(bundle, agents)
    emm = _em_matrix(bundle, agents)
    n = bundle["n"]
    of1, oem = np.zeros(n), np.zeros(n)
    picks = []
    for k in sorted(set(folds.tolist())):
        tr, te = folds != k, folds == k
        if not tr.any():
            j = int(f1m.mean(0).argmax())
        else:
            j = int(f1m[tr].mean(0).argmax())
        picks.append(agents[j])
        of1[te] = f1m[te, j]
        oem[te] = emm[te, j]
    top = max(set(picks), key=picks.count) if picks else agents[0]
    return of1, oem, top


def _one_weight_per_agent_oof(bundle: Dict[str, Any], agents: Sequence[str]) -> Tuple[np.ndarray, np.ndarray]:
    """Coordinate-ascent fixed weight per agent (OOF)."""
    folds = bundle["folds"]
    mat = bundle["matrix"]
    golds = bundle["golds"]
    n, m = bundle["n"], len(agents)
    f1m = _f1_matrix(bundle, agents)
    cache: Dict[Tuple[float, ...], Tuple[np.ndarray, np.ndarray]] = {}

    def eval_w(x: Tuple[float, ...]) -> Tuple[np.ndarray, np.ndarray]:
        if x not in cache:
            ws = np.exp(np.array(x, dtype=np.float64))
            preds = [majority_vote_pick([mat[a][i] for a in agents], ws) for i in range(n)]
            cache[x] = score_arrays(preds, golds)
        return cache[x]

    of1, oem = np.zeros(n), np.zeros(n)
    levels = (0.0, 1.0, 2.0)
    for k in sorted(set(folds.tolist())):
        tr, te = folds != k, folds == k
        if not tr.any():
            f1_0, em_0 = eval_w((1.0,) * m)
            of1[te], oem[te] = f1_0[te], em_0[te]
            continue
        avg = f1m[tr].mean(0)
        med = float(np.median(avg))
        init = tuple(2.0 if v > med else 0.0 for v in avg)
        best_x = (1.0,) * m
        best_s = float(eval_w(best_x)[0][tr].mean())
        for x in ((1.0,) * m, init):
            s = float(eval_w(x)[0][tr].mean())
            for _ in range(2):
                moved = False
                for j in range(m):
                    for lv in levels:
                        if lv == x[j]:
                            continue
                        y = x[:j] + (lv,) + x[j + 1 :]
                        c = float(eval_w(y)[0][tr].mean())
                        if c > s + 1e-9:
                            x, s, moved = y, c, True
                if not moved:
                    break
            if s > best_s + 1e-9:
                best_x, best_s = x, s
        f1_b, em_b = eval_w(best_x)
        of1[te], oem[te] = f1_b[te], em_b[te]
    return of1, oem


def _eval_pool(
    bundle: Dict[str, Any],
    agents: Sequence[str],
    seeds: int = 3,
    run_agent_w: bool = False,
) -> Dict[str, Any]:
    """Evaluate Majority Vote, MBR, Best Single, MSE Scorer, Listwise Scorer on `agents`."""
    n = bundle["n"]
    golds = bundle["golds"]
    groups = bundle["groups"]
    folds = bundle["folds"]
    is_yn = bundle["is_yesno"]
    task = bundle["task"]
    mat = bundle["matrix"]
    answers_list = [[mat[a][i] for a in agents] for i in range(n)]

    # 0-train baselines
    mv_preds = [majority_vote_pick(answers_list[i]) for i in range(n)]
    mv_f1, mv_em = score_arrays(mv_preds, golds)
    mbr_preds = [mbr_pick(answers_list[i], is_yesno=bool(is_yn[i])) for i in range(n)]
    mbr_f1, mbr_em = score_arrays(mbr_preds, golds)
    bs_f1, bs_em, bs_name = _best_single_oof(bundle, agents)

    # Ceiling
    f1m = _f1_matrix(bundle, agents)
    emm = _em_matrix(bundle, agents)
    ceil_f1, ceil_em = f1m.max(axis=1), emm.max(axis=1)

    # Learned scorers (5-fold CV)
    data_mse = build_candidate_dataset(bundle["questions"], answers_list, agents, use_rich_interactions=False)
    mse_runs, _ = cross_validate_scorer(data_mse, folds, mode="mse", seeds=seeds)
    mse_f1, mse_em = eval_chosen_seeds(mse_runs, golds)

    data_lw = build_candidate_dataset(bundle["questions"], answers_list, agents, use_rich_interactions=True)
    lw_runs, _ = cross_validate_scorer(data_lw, folds, mode="listwise", seeds=seeds)
    lw_f1, lw_em = eval_chosen_seeds(lw_runs, golds)

    res: Dict[str, Any] = {
        "n_agents": len(agents),
        "agents": list(agents),
        "majority_vote": summarize_scores(mv_f1, mv_em, is_yn, task),
        "mbr_f1": summarize_scores(mbr_f1, mbr_em, is_yn, task, ref_f1=mv_f1, groups=groups),
        "best_single": dict(summarize_scores(bs_f1, bs_em, is_yn, task), picked=bs_name),
        "mse_scorer": summarize_scores(mse_f1, mse_em, is_yn, task, ref_f1=bs_f1, groups=groups),
        "listwise_scorer": summarize_scores(lw_f1, lw_em, is_yn, task, ref_f1=mse_f1, groups=groups),
        "listwise_vs_mbr": boot_ci(lw_f1 - mbr_f1, groups),
        "listwise_vs_best_single": boot_ci(lw_f1 - bs_f1, groups),
        "mse_vs_mbr": boot_ci(mse_f1 - mbr_f1, groups),
        "ceiling": summarize_scores(ceil_f1, ceil_em, is_yn, task),
        "_raw_f1": {"mse": mse_f1, "listwise": lw_f1, "mbr": mbr_f1, "best_single": bs_f1, "mv": mv_f1},
    }
    if run_agent_w:
        aw_f1, aw_em = _one_weight_per_agent_oof(bundle, agents)
        res["weight_per_agent"] = summarize_scores(aw_f1, aw_em, is_yn, task)
        res["mse_vs_agent_w"] = boot_ci(mse_f1 - aw_f1, groups)
        res["listwise_vs_agent_w"] = boot_ci(lw_f1 - aw_f1, groups)
    return res


def _nested_best_prompt_agents(
    bundle: Dict[str, Any],
    llms: Sequence[str],
    k_per_llm: int,
    folds: np.ndarray,
    mode: str = "per_backbone",
) -> Tuple[List[List[str]], List[str]]:
    """
    For each outer fold k, select `k_per_llm` prompts INSIDE training folds (folds != k).
    - mode="per_backbone": each backbone picks its own best k prompts on tr.
    - mode="global_fixed": all backbones share the same k prompts maximizing mean F1 on tr.
    Returns `(agents_per_outer_fold, majority_chosen_agents)`.
    """
    prompts = bundle["prompts"]
    per_fold: List[List[str]] = []
    votes: Dict[str, int] = {}
    unique_f = sorted(set(folds.tolist()))
    for k in unique_f:
        tr = np.where(folds != k)[0]
        if len(tr) == 0:
            tr = np.arange(bundle["n"])
        picked: List[str] = []
        if mode == "global_fixed":
            scores = []
            for p in prompts:
                vals = [
                    np.mean([f1_score(bundle["matrix"][agent_id(m, p)][i], bundle["golds"][i]) for i in tr])
                    for m in llms
                ]
                scores.append((float(np.mean(vals)), p))
            scores.sort(key=lambda x: -x[0])
            top_p = [p for _, p in scores[:k_per_llm]]
            for m in llms:
                for p in top_p:
                    picked.append(agent_id(m, p))
        else:
            for m in llms:
                scores = []
                for p in prompts:
                    aid = agent_id(m, p)
                    v = float(np.mean([f1_score(bundle["matrix"][aid][i], bundle["golds"][i]) for i in tr]))
                    scores.append((v, p))
                scores.sort(key=lambda x: -x[0])
                for _, p in scores[:k_per_llm]:
                    picked.append(agent_id(m, p))
        per_fold.append(picked)
        for a in picked:
            votes[a] = votes.get(a, 0) + 1
    top_global = sorted(votes.items(), key=lambda x: (-x[1], x[0]))[: len(llms) * k_per_llm]
    return per_fold, [a for a, _ in top_global]


def _eval_nested_prompt_pool(
    bundle: Dict[str, Any],
    llms: Sequence[str],
    k_per_llm: int,
    mode: str = "per_backbone",
    seeds: int = 2,
) -> Dict[str, Any]:
    """Strictly Nested-CV evaluation where prompt selection happens inside each outer training fold."""
    folds = bundle["folds"]
    unique_f = sorted(set(folds.tolist()))
    n = bundle["n"]
    golds = bundle["golds"]
    is_yn = bundle["is_yesno"]
    task = bundle["task"]
    mat = bundle["matrix"]

    per_fold_agents, rep_agents = _nested_best_prompt_agents(bundle, llms, k_per_llm, folds, mode=mode)
    mbr_preds = [""] * n
    mv_preds = [""] * n
    bs_f1, bs_em = np.zeros(n), np.zeros(n)
    mse_preds_seeds = [[""] * n for _ in range(seeds)]
    lw_preds_seeds = [[""] * n for _ in range(seeds)]

    for fi, k in enumerate(unique_f):
        ag_k = per_fold_agents[fi]
        tr = np.where(folds != k)[0].tolist()
        te = np.where(folds == k)[0].tolist()
        if not tr:
            tr = list(te)
        ans_all = [[mat[a][i] for a in ag_k] for i in range(n)]
        for i in te:
            mv_preds[i] = majority_vote_pick(ans_all[i])
            mbr_preds[i] = mbr_pick(ans_all[i], is_yesno=bool(is_yn[i]))

        # Best single within ag_k chosen on tr
        f1m = _f1_matrix(bundle, ag_k)
        emm = _em_matrix(bundle, ag_k)
        best_j = int(f1m[tr].mean(0).argmax())
        for i in te:
            bs_f1[i] = f1m[i, best_j]
            bs_em[i] = emm[i, best_j]

        # Fit MSE & Listwise on tr, predict te
        from large4.scorers import _fit_predict_listwise_scorer, _fit_predict_mse_scorer

        d_mse = build_candidate_dataset(bundle["questions"], ans_all, ag_k, use_rich_interactions=False)
        d_lw = build_candidate_dataset(bundle["questions"], ans_all, ag_k, use_rich_interactions=True)
        tr_ok = [i for i in tr if len(d_mse[i][1]) > 0]
        te_ok = [i for i in te if len(d_mse[i][1]) > 0]
        if tr_ok and te_ok:
            for s in range(seeds):
                pm = _fit_predict_mse_scorer(d_mse, tr_ok, te_ok, seed=s)
                pl = _fit_predict_listwise_scorer(d_lw, tr_ok, te_ok, seed=s)
                for i in te_ok:
                    mse_preds_seeds[s][i] = d_mse[i][1][int(np.argmax(pm[i]))]
                    lw_preds_seeds[s][i] = d_lw[i][1][int(np.argmax(pl[i]))]

    mv_f1, mv_em = score_arrays(mv_preds, golds)
    mbr_f1, mbr_em = score_arrays(mbr_preds, golds)
    mse_f1, mse_em = eval_chosen_seeds(mse_preds_seeds, golds)
    lw_f1, lw_em = eval_chosen_seeds(lw_preds_seeds, golds)

    return {
        "n_agents": len(llms) * k_per_llm,
        "representative_agents": rep_agents,
        "selection_mode": mode,
        "majority_vote": summarize_scores(mv_f1, mv_em, is_yn, task),
        "mbr_f1": summarize_scores(mbr_f1, mbr_em, is_yn, task),
        "best_single": summarize_scores(bs_f1, bs_em, is_yn, task),
        "mse_scorer": summarize_scores(mse_f1, mse_em, is_yn, task),
        "listwise_scorer": summarize_scores(lw_f1, lw_em, is_yn, task),
        "_raw_f1": {"mse": mse_f1, "listwise": lw_f1, "mbr": mbr_f1, "best_single": bs_f1},
    }


def _strip_raw(d: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in d.items() if not k.startswith("_")}


def run_e1b_and_e2a(bundle: Dict[str, Any], seeds: int = 3) -> Tuple[Dict[str, Any], List[str], List[str]]:
    task = bundle["task"]
    groups = bundle["groups"]
    prompts = bundle["prompts"]
    agents_4x6 = [agent_id(m, p) for m in LARGE4_BACKBONES for p in prompts]
    agents_3x6 = [agent_id(m, p) for m in VLLM3_BACKBONES for p in prompts]
    agents_4raw = [agent_id(m, "raw") for m in LARGE4_BACKBONES]
    agents_3raw = [agent_id(m, "raw") for m in VLLM3_BACKBONES]

    log(f"[{task}] E1b/E2a: evaluating 4x6, 3x6, 3x2, 3x2_global, 3x1, 4raw, 3raw ...")
    r4x6 = _eval_pool(bundle, agents_4x6, seeds=seeds, run_agent_w=True)
    r3x6 = _eval_pool(bundle, agents_3x6, seeds=seeds, run_agent_w=True)
    r3x2 = _eval_nested_prompt_pool(bundle, VLLM3_BACKBONES, k_per_llm=2, mode="per_backbone", seeds=seeds)
    r3x2g = _eval_nested_prompt_pool(bundle, VLLM3_BACKBONES, k_per_llm=2, mode="global_fixed", seeds=seeds)
    r3x1 = _eval_nested_prompt_pool(bundle, VLLM3_BACKBONES, k_per_llm=1, mode="per_backbone", seeds=seeds)
    r4raw = _eval_pool(bundle, agents_4raw, seeds=seeds, run_agent_w=False)
    r3raw = _eval_pool(bundle, agents_3raw, seeds=seeds, run_agent_w=False)

    # Mixtral pruning gate: 3x6 vs 4x6 on MSE Scorer & Listwise Scorer
    prune_mse_ci = boot_ci(r3x6["_raw_f1"]["mse"] - r4x6["_raw_f1"]["mse"], groups)
    prune_lw_ci = boot_ci(r3x6["_raw_f1"]["listwise"] - r4x6["_raw_f1"]["listwise"], groups)
    prune_ok = (prune_mse_ci[1] >= -1.0) or (prune_mse_ci[2] >= 0.0)

    comparisons = {
        "3x6_minus_4x6_mse": prune_mse_ci,
        "3x6_minus_4x6_listwise": prune_lw_ci,
        "3x2_minus_3x6_mse": boot_ci(r3x2["_raw_f1"]["mse"] - r3x6["_raw_f1"]["mse"], groups),
        "3x2_minus_3x6_listwise": boot_ci(r3x2["_raw_f1"]["listwise"] - r3x6["_raw_f1"]["listwise"], groups),
        "3x2_global_minus_3x6_listwise": boot_ci(r3x2g["_raw_f1"]["listwise"] - r3x6["_raw_f1"]["listwise"], groups),
        "3x1_minus_3x6_mse": boot_ci(r3x1["_raw_f1"]["mse"] - r3x6["_raw_f1"]["mse"], groups),
        "3x1_minus_3x6_listwise": boot_ci(r3x1["_raw_f1"]["listwise"] - r3x6["_raw_f1"]["listwise"], groups),
        "3raw_minus_4raw_mse": boot_ci(r3raw["_raw_f1"]["mse"] - r4raw["_raw_f1"]["mse"], groups),
        "3x1_minus_3raw_listwise": boot_ci(r3x1["_raw_f1"]["listwise"] - r3raw["_raw_f1"]["listwise"], groups),
    }

    out = {
        "pools": {
            "4x6": _strip_raw(r4x6),
            "3x6_no_mixtral": _strip_raw(r3x6),
            "3x2_nested_per_bb": _strip_raw(r3x2),
            "3x2_nested_global": _strip_raw(r3x2g),
            "3x1_nested_best_prompt": _strip_raw(r3x1),
            "4raw": _strip_raw(r4raw),
            "3raw_no_mixtral": _strip_raw(r3raw),
        },
        "comparisons_95ci": comparisons,
        "mixtral_prune_gate_pass": bool(prune_ok),
    }
    return out, r3x1["representative_agents"], agents_3raw


def _call_cost_sec(agent: str, latency_map: Dict[str, float]) -> float:
    bb, _ = parse_backbone_role(agent)
    return float(latency_map.get(bb, 1.5))


def _eval_order_stopping(
    bundle: Dict[str, Any],
    order: Sequence[str],
    latency_map: Dict[str, float],
    seeds: int = 2,
) -> Dict[str, Any]:
    """
    Evaluate one fixed call ordering `order` (length 3: e.g. Strong-First or Fast-First) with:
      - Always k = 1, 2, 3
      - Agreement Cascade (0-train, k_init=2, threshold tau sweep, MBR pick)
      - Learned Stopping ({STOP, ASK}, k=1..3, price p sweep)
    Also returns per-backbone call rates so `recompute_pareto.py` can re-weight by real telemetry instantly!
    """
    task = bundle["task"]
    n = bundle["n"]
    golds = bundle["golds"]
    groups = bundle["groups"]
    folds = bundle["folds"]
    is_yn = bundle["is_yesno"]
    mat = bundle["matrix"]
    order = list(order)
    k_max = len(order)

    # Items & token stats
    items = [
        Item(q["qid"], task, q["question"], q["context"], NoKG(), {a: mat[a][i] for a in order})
        for i, q in enumerate(bundle["questions"])
    ]
    reader = StateReader(order)
    actions = Actions(review=False, exchange=False, kg_exchange=False, max_calls=k_max)

    def _cost_stats(chosen_steps: np.ndarray) -> Dict[str, Any]:
        # chosen_steps[i] = integer number of agents called (1..k_max)
        calls_per_bb = {parse_backbone_role(order[j])[0]: float(np.mean(chosen_steps > j)) for j in range(k_max)}
        sec = np.array([sum(_call_cost_sec(order[j], latency_map) for j in range(int(c))) for c in chosen_steps], dtype=np.float64)
        tin = np.array([sum(int(bundle["tokens_in"][order[j]][i]) for j in range(int(c))) for i, c in enumerate(chosen_steps)], dtype=np.float64)
        tout = np.array([sum(int(bundle["tokens_out"][order[j]][i]) for j in range(int(c))) for i, c in enumerate(chosen_steps)], dtype=np.float64)
        return {
            "calls": round(float(chosen_steps.mean()), 3),
            "est_sec_per_q": round(float(sec.mean()), 3),
            "tokens_in": round(float(tin.mean()), 1),
            "tokens_out": round(float(tout.mean()), 1),
            "calls_by_backbone": {k: round(v, 4) for k, v in calls_per_bb.items()},
        }

    # 1. Always-k (0-train MBR for k=1..k_max)
    res: Dict[str, Any] = {}
    always_f1: Dict[int, np.ndarray] = {}
    for k in range(1, k_max + 1):
        preds = [mbr_pick([mat[a][i] for a in order[:k]], is_yesno=bool(is_yn[i])) for i in range(n)]
        f1, em = score_arrays(preds, golds)
        always_f1[k] = f1
        steps = np.full(n, k, dtype=np.float64)
        res[f"mbr_always_{k}"] = dict(summarize_scores(f1, em, is_yn, task), **_cost_stats(steps))

    # 2. Agreement Cascade (0-train, k_init=2, ask 3rd if F1(a1, a2) < tau)
    for tau in CASCADE_TAUS:
        preds = []
        steps = np.zeros(n, dtype=np.float64)
        for i in range(n):
            a1, a2 = mat[order[0]][i], mat[order[1]][i]
            ag = f1_score(a1, a2)
            if ag >= tau or k_max <= 2:
                k_use = 2
            else:
                k_use = k_max
            steps[i] = k_use
            preds.append(mbr_pick([mat[a][i] for a in order[:k_use]], is_yesno=bool(is_yn[i])))
        f1, em = score_arrays(preds, golds)
        entry = summarize_scores(f1, em, is_yn, task, ref_f1=always_f1[k_max], groups=groups)
        entry.update(_cost_stats(steps))
        res[f"cascade_k2_tau_{tau:g}"] = entry

    # 3. Learned Stopping ({STOP, ASK}, k=1..k_max) with ActionRouter
    rules = {
        f"scorer_always_{k}": (lambda kk: lambda item, path, geo, allowed: ASK if len(path) < kk else STOP)(k)
        for k in range(1, k_max + 1)
    }
    f1_store: Dict[str, np.ndarray] = {}
    em_store: Dict[str, np.ndarray] = {}
    step_store: Dict[str, np.ndarray] = {}

    def _put(name: str, si: int, te: np.ndarray, ans_te: List[str], spent_te: List[int]) -> None:
        if name not in f1_store:
            f1_store[name] = np.zeros((seeds, n), dtype=np.float64)
            em_store[name] = np.zeros((seeds, n), dtype=np.float64)
            step_store[name] = np.zeros((seeds, n), dtype=np.float64)
        f1_store[name][si, te] = [f1_score(x, golds[i]) for x, i in zip(ans_te, te)]
        em_store[name][si, te] = [float(exact_match(x, golds[i])) for x, i in zip(ans_te, te)]
        step_store[name][si, te] = spent_te

    unique_f = sorted(set(folds.tolist()))
    for fk in unique_f:
        tr = np.where(folds != fk)[0]
        te = np.where(folds == fk)[0]
        if len(tr) == 0 or len(te) == 0:
            continue
        train_items = [items[i] for i in tr]
        train_golds = [golds[i] for i in tr]
        train_groups = [groups[i] for i in tr]
        test_items = [items[i] for i in te]
        for si in range(seeds):
            tbl = build_table(reader, train_items, train_golds, train_groups, folds[tr], order, actions, si)
            scorer = fit_final_scorer(reader, train_items, train_golds, order, actions, si)
            for name, rule in rules.items():
                ans_te, sp_te, _ = run_policy(RulePolicy(reader, order, actions, scorer, rule), test_items)
                _put(name, si, te, ans_te, sp_te)
            for price in PRICES:
                router = ActionRouter(reader, order, actions, "flat", price, "lgbm", si).fit(tbl, scorer)
                ans_te, sp_te, _ = run_policy(router, test_items)
                _put(f"learned_stop_p_{price:g}", si, te, ans_te, sp_te)

    ref_key = f"scorer_always_{k_max}"
    ref_f1_all = f1_store[ref_key].mean(axis=0) if ref_key in f1_store else always_f1[k_max]
    for name in f1_store:
        f1_m = f1_store[name].mean(axis=0)
        em_m = em_store[name].mean(axis=0)
        sp_m = step_store[name].mean(axis=0)
        entry = summarize_scores(f1_m, em_m, is_yn, task, ref_f1=ref_f1_all, groups=groups)
        entry.update(_cost_stats(sp_m))
        res[name] = entry

    return {"order": order, "policies": res}


def run_e2b(
    bundle: Dict[str, Any],
    agents_3raw: List[str],
    rep_3x1: List[str],
    latency_map: Dict[str, float],
    seeds: int = 2,
) -> Dict[str, Any]:
    task = bundle["task"]
    log(f"[{task}] E2b: Strong-First vs Fast-First stopping & Pareto ...")
    # Build orderings on direct (raw) pool
    strong_raw = [agent_id("gpt_oss_20b", "raw"), agent_id("qwen2p5_7b", "raw"), agent_id("llama3_8b", "raw")]
    fast_raw = [agent_id("qwen2p5_7b", "raw"), agent_id("llama3_8b", "raw"), agent_id("gpt_oss_20b", "raw")]
    strong_raw = [a for a in strong_raw if a in agents_3raw]
    fast_raw = [a for a in fast_raw if a in agents_3raw]

    # Map representative 3x1 agents into strong-first / fast-first order
    by_bb = {parse_backbone_role(a)[0]: a for a in rep_3x1}
    strong_3x1 = [by_bb[m] for m in ("gpt_oss_20b", "qwen2p5_7b", "llama3_8b") if m in by_bb]
    fast_3x1 = [by_bb[m] for m in ("qwen2p5_7b", "llama3_8b", "gpt_oss_20b") if m in by_bb]

    r_strong = _eval_order_stopping(bundle, strong_raw, latency_map, seeds=seeds)
    r_fast = _eval_order_stopping(bundle, fast_raw, latency_map, seeds=seeds)
    r_strong_bp = _eval_order_stopping(bundle, strong_3x1, latency_map, seeds=seeds) if len(strong_3x1) == 3 else {}
    r_fast_bp = _eval_order_stopping(bundle, fast_3x1, latency_map, seeds=seeds) if len(fast_3x1) == 3 else {}

    # Key diagnostic: Fast-First at k=1 F1 drop vs Strong-First k=1 and vs k=3
    ff_k1_vs_sf_k1 = round(r_fast["policies"]["mbr_always_1"]["f1"] - r_strong["policies"]["mbr_always_1"]["f1"], 2)
    ff_k1_vs_k3 = round(r_fast["policies"]["mbr_always_1"]["f1"] - r_fast["policies"]["mbr_always_3"]["f1"], 2)
    sf_k1_vs_k3 = round(r_strong["policies"]["mbr_always_1"]["f1"] - r_strong["policies"]["mbr_always_3"]["f1"], 2)

    return {
        "strong_first_3raw": r_strong,
        "fast_first_3raw": r_fast,
        "strong_first_3x1": r_strong_bp,
        "fast_first_3x1": r_fast_bp,
        "k1_diagnostics": {
            "fast_k1_minus_strong_k1_f1": ff_k1_vs_sf_k1,
            "fast_k1_minus_k3_f1": ff_k1_vs_k3,
            "strong_k1_minus_k3_f1": sf_k1_vs_k3,
            "recommend_logprobs_backfill": bool(ff_k1_vs_k3 < -4.0 or ff_k1_vs_sf_k1 < -4.0),
        },
    }


def run_e2c_qwen9b(bundle: Dict[str, Any], rep_3x1: List[str], seeds: int = 3) -> Dict[str, Any]:
    task = bundle["task"]
    q9 = bundle["qwen9b"]
    if not q9["available"]:
        return {"available": False}
    log(f"[{task}] E2c: Plug-and-Play + Qwen3.5-9B (0 GPU) ...")

    golds = bundle["golds"]
    groups = bundle["groups"]
    folds = bundle["folds"]
    is_yn = bundle["is_yesno"]
    n = bundle["n"]

    # Pick best Qwen3.5-9B prompt cleanly (report all available prompts too)
    per_prompt_9b: Dict[str, Any] = {}
    prompt_f1s: Dict[str, np.ndarray] = {}
    for bp in q9["prompts"]:
        aid = agent_id("qwen3p5_9b", bp)
        f1, em = score_arrays(q9["matrix"][aid], golds)
        prompt_f1s[bp] = f1
        per_prompt_9b[bp] = summarize_scores(f1, em, is_yn, task)

    best_bp = "raw" if "raw" in q9["prompts"] else max(q9["prompts"], key=lambda p: float(prompt_f1s[p].mean()))
    aid_9b = agent_id("qwen3p5_9b", best_bp)
    f1_9b, em_9b = score_arrays(q9["matrix"][aid_9b], golds)

    # Combined matrix including Qwen3.5-9B
    ext_mat = dict(bundle["matrix"])
    ext_mat[aid_9b] = q9["matrix"][aid_9b]
    ext_bundle = dict(bundle, matrix=ext_mat)

    aid_20b = agent_id("gpt_oss_20b", "raw")
    f1_20b, em_20b = score_arrays(ext_mat[aid_20b], golds)
    aid_7b = agent_id("qwen2p5_7b", "raw")

    # Best of 2 single references for CI comparison
    best_single_ref = f1_9b if float(f1_9b.mean()) >= float(f1_20b.mean()) else f1_20b
    best_single_label = f"qwen3p5_9b:{best_bp}" if float(f1_9b.mean()) >= float(f1_20b.mean()) else "gpt_oss_20b:raw"

    combos = {
        "9b_plus_20b": [aid_9b, aid_20b],
        "9b_plus_20b_plus_7b": [aid_9b, aid_20b, aid_7b],
        "9b_plus_3x1": [aid_9b] + [a for a in rep_3x1 if a != aid_9b],
    }
    combo_res: Dict[str, Any] = {}
    for cname, ags in combos.items():
        ans_list = [[ext_mat[a][i] for a in ags] for i in range(n)]
        mbr_p = [mbr_pick(ans_list[i], is_yesno=bool(is_yn[i])) for i in range(n)]
        mbr_f1, mbr_em = score_arrays(mbr_p, golds)
        d_mse = build_candidate_dataset(ext_bundle["questions"], ans_list, ags, use_rich_interactions=False)
        mse_runs, _ = cross_validate_scorer(d_mse, folds, mode="mse", seeds=seeds)
        mse_f1, mse_em = eval_chosen_seeds(mse_runs, golds)
        d_lw = build_candidate_dataset(ext_bundle["questions"], ans_list, ags, use_rich_interactions=True)
        lw_runs, _ = cross_validate_scorer(d_lw, folds, mode="listwise", seeds=seeds)
        lw_f1, lw_em = eval_chosen_seeds(lw_runs, golds)
        f1m = np.array([[f1_score(ext_mat[a][i], golds[i]) for a in ags] for i in range(n)])
        ceil_f1 = f1m.max(axis=1)
        combo_res[cname] = {
            "agents": ags,
            "mbr_f1": summarize_scores(mbr_f1, mbr_em, is_yn, task, ref_f1=best_single_ref, groups=groups),
            "mse_scorer": summarize_scores(mse_f1, mse_em, is_yn, task, ref_f1=best_single_ref, groups=groups),
            "listwise_scorer": summarize_scores(lw_f1, lw_em, is_yn, task, ref_f1=best_single_ref, groups=groups),
            "ceiling_f1": pct(ceil_f1),
        }

    return {
        "available": True,
        "picked_9b_prompt": best_bp,
        "per_prompt_9b": per_prompt_9b,
        "qwen3p5_9b_single": summarize_scores(f1_9b, em_9b, is_yn, task),
        "gpt_oss_20b_single": summarize_scores(f1_20b, em_20b, is_yn, task),
        "best_single_ref": best_single_label,
        "combinations": combo_res,
    }


def _render_report(results: Dict[str, Any]) -> str:
    L = [
        "# Large-4 Axis 1 Report — E1b (Mixtral & Best-Prompt) + E2 (Scorer, Stopping, +Qwen3.5-9B)",
        "",
        f"- Telemetry measured: `{results['meta']['telemetry_measured']}` (`{results['meta']['telemetry_path']}`)",
        f"- Limit: `{results['meta']['limit']}`, Seeds: `{results['meta']['seeds']}`",
        "",
    ]
    for task in results["tasks"]:
        tr = results["tasks"][task]
        aud = tr["audit"]
        L += [f"## {task.upper()} (n={aud['n_questions']}, groups={aud['n_groups']}, yes/no={aud['yesno_share_pct']}%)", ""]
        # Audit summary
        L += ["### Data Audit", "", "| LLM | Missing | Empty/Invalid | Cut-off | Tin | Tout |", "| :-- | --: | --: | --: | --: | --: |"]
        for llm, s in aud["by_llm"].items():
            L.append(f"| {llm} | {s['missing']} | {s['empty_or_invalid']} | {s['cut_off']} | {s['mean_tokens_in']} | {s['mean_tokens_out']} |")
        if aud.get("qwen9b"):
            for bp, s in aud["qwen9b"].items():
                L.append(f"| qwen3p5_9b:{bp} | {s['missing']} | {s['empty_or_invalid']} | - | {s['mean_tin']} | {s['mean_tout']} |")
        L += [""]

        # E1b / E2a table
        L += ["### E1b & E2a — Pools & Aggregators (5-fold Nested CV)", "", "| Pool | Best Single | MV | MBR (0-train) | MSE Scorer | Listwise Scorer | Ceiling |", "| :-- | --: | --: | --: | --: | --: | --: |"]
        for pname, p in tr["e1b_e2a"]["pools"].items():
            L.append(
                f"| {pname} ({p['n_agents']}) | {p['best_single']['f1']} | {p['majority_vote']['f1']} | "
                f"{p['mbr_f1']['f1']} | {p['mse_scorer']['f1']} | {p['listwise_scorer']['f1']} | "
                f"{p['ceiling']['f1'] if 'ceiling' in p else '-'} |"
            )
        L += [""]
        c = tr["e1b_e2a"]["comparisons_95ci"]
        L += [
            f"- **Mixtral prune gate (`3x6 - 4x6`)**: MSE {fmt_ci(c['3x6_minus_4x6_mse'])}, Listwise {fmt_ci(c['3x6_minus_4x6_listwise'])} → pass=`{tr['e1b_e2a']['mixtral_prune_gate_pass']}`",
            f"- `3x2_nested - 3x6` Listwise: {fmt_ci(c['3x2_minus_3x6_listwise'])}; `3x1_nested - 3x6` Listwise: {fmt_ci(c['3x1_minus_3x6_listwise'])}",
            "",
        ]
        if task == "vimqa":
            L += ["#### ViMQA Non-Yes/No Slice", "", "| Pool | Best Single | MBR | MSE Scorer | Listwise Scorer |", "| :-- | --: | --: | --: | --: |"]
            for pname, p in tr["e1b_e2a"]["pools"].items():
                L.append(
                    f"| {pname} | {p['best_single']['non_yesno']['f1']} | {p['mbr_f1']['non_yesno']['f1']} | "
                    f"{p['mse_scorer']['non_yesno']['f1']} | {p['listwise_scorer']['non_yesno']['f1']} |"
                )
            L += [""]

        # E2b Stopping
        kd = tr["e2b"]["k1_diagnostics"]
        L += [
            "### E2b — Early Stopping (Strong-First vs Fast-First, 3raw)",
            "",
            f"- k=1 diagnostics: `Fast k=1 - Strong k=1` = **{kd['fast_k1_minus_strong_k1_f1']:+.2f}**, `Fast k=1 - k=3` = **{kd['fast_k1_minus_k3_f1']:+.2f}**, recommend logprobs backfill = `{kd['recommend_logprobs_backfill']}`",
            "",
            "| Order | Policy | F1 | Calls | est s/q | Δ vs k=3 (95% CI) |",
            "| :-- | :-- | --: | --: | --: | :-- |",
        ]
        for olabel in ("strong_first_3raw", "fast_first_3raw"):
            pols = tr["e2b"][olabel]["policies"]
            for pk in ("mbr_always_1", "mbr_always_2", "mbr_always_3", "cascade_k2_tau_0.7", "cascade_k2_tau_0.85", "learned_stop_p_0.005", "learned_stop_p_0.01", "learned_stop_p_0.02"):
                if pk in pols:
                    v = pols[pk]
                    ci = fmt_ci(v["diff_ci"]) if "diff_ci" in v else "-"
                    L.append(f"| {olabel} | {pk} | {v['f1']} | {v['calls']} | {v['est_sec_per_q']} | {ci} |")
        L += [""]

        # E2c Qwen3.5-9B
        e2c = tr["e2c"]
        if e2c.get("available"):
            L += [
                f"### E2c — Plug-and-Play + Qwen3.5-9B (ref: `{e2c['best_single_ref']}`)",
                "",
                "| Combo | MBR F1 | MSE Scorer | Listwise Scorer | Listwise vs Best Single (95% CI) | Ceiling |",
                "| :-- | --: | --: | --: | :-- | --: |",
            ]
            L.append(f"| Qwen3.5-9B ({e2c['picked_9b_prompt']}) | {e2c['qwen3p5_9b_single']['f1']} | - | - | - | - |")
            L.append(f"| gpt-oss-20b (raw) | {e2c['gpt_oss_20b_single']['f1']} | - | - | - | - |")
            for cname, cv in e2c["combinations"].items():
                L.append(
                    f"| {cname} | {cv['mbr_f1']['f1']} | {cv['mse_scorer']['f1']} | {cv['listwise_scorer']['f1']} | "
                    f"{fmt_ci(cv['listwise_scorer']['diff_ci'])} | {cv['ceiling_f1']} |"
                )
            L += [""]
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=str(REPO))
    ap.add_argument("--out", required=True)
    ap.add_argument("--telemetry", default="")
    ap.add_argument("--tasks", default=",".join(TASKS))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seeds", type=int, default=3)
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    repo_root = Path(args.repo)
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]

    _, is_measured = load_backbone_latencies(args.telemetry or None)
    results: Dict[str, Any] = {
        "meta": {
            "telemetry_path": args.telemetry or "proxy_defaults",
            "telemetry_measured": is_measured,
            "limit": args.limit,
            "seeds": args.seeds,
            "tasks": tasks,
        },
        "tasks": {},
    }

    for task in tasks:
        bundle = load_task_bundle(task, repo_root=repo_root, split="validation", limit=args.limit, include_qwen9b=True)
        latency_map, _ = load_backbone_latencies(args.telemetry or None, lang=bundle["lang"])
        e1b_e2a, rep_3x1, agents_3raw = run_e1b_and_e2a(bundle, seeds=args.seeds)
        e2b = run_e2b(bundle, agents_3raw, rep_3x1, latency_map, seeds=min(args.seeds, 2) if args.limit else args.seeds)
        e2c = run_e2c_qwen9b(bundle, rep_3x1, seeds=args.seeds)
        results["tasks"][task] = {
            "audit": bundle["audit"],
            "e1b_e2a": e1b_e2a,
            "e2b": e2b,
            "e2c": e2c,
        }
        write_json(results, out_dir / "e1b_e2_results.json")
        log(f"[{task}] saved checkpoint")

    (out_dir / "e1b_e2_report.md").write_text(_render_report(results), encoding="utf-8")
    log("DONE E1b+E2")


if __name__ == "__main__":
    main()
