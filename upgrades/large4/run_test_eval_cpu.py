# -*- coding: utf-8 -*-
"""
Step 4B (Kaggle CPU) — Single-Shot Full Evaluation of Frozen Large-4 B-Lite Config on `test` (6,699 questions).

Trains ALL learned components (Best Single selection, Listwise/MSE Answer Scorer, Learned Stopping ActionRouter,
H2a Mixed-VI Router, H3 Continual warm-start) STRICTLY on `validation` (with test golds masked during feature building),
and evaluates ONCE on `test` using `results/large_model/two_axis/frozen_large4_config.json`.

Covers:
  - Axis 1 (Pools & Aggregators): Best Single (val-selected), Majority Vote, MBR F1 (0-train), MSE Scorer,
    Listwise Scorer, Oracle Ceiling across `3x3` (9c), `3x2` (6c), `3x1` (3c), `3raw` (3c).
  - Axis 1 (Early Stopping & Real-Latency Pareto): Strong-First & Fast-First (`3raw` & `3x1`), Learned Stopping
    (`p=0.005` locked + full price sweep) + 0-train Agreement Cascade (`k_init=2, tau=0.85`), with measured L4 `s/q`.
  - Axis 1 (Plug-and-Play + Qwen3.5-9B, 0 GPU): Standalone `Qwen3.5-9B`, `9b_plus_20b_raw`, `9b_plus_20b_plus_7b_raw`, `9b_plus_3x1`.
  - Axis 2 (Passed Branches ONLY — H1b & H2b dropped):
      * H1a: Paragraph-Entity PPR isolation on `test` HotpotQA & ViMQA.
      * H2a: `Mixed-VI` First-Agent Routing (`Static 20B/7B`, `Format-only`, `Text-only`, `Graph-Topo`, `Text+Graph`).
      * H3: Continual Learning (`Label-Free`, `eps in {0.10, 0.15}`, 5 seeds) on `C1_VI`, `C2`, `C3b` (+ honesty `C1_EN`, `C3a`),
            including `KG-Graph-Only` vs `Question-Cue-Only` vs `Full KG-Abstract (11)`.

Guardrails:
  - Refuses to touch `split="test"` unless `--confirm-single-shot-test` is passed.
  - Supports `--smoke-val-only` to dry-run the ENTIRE train->eval pipeline on `validation` (fold 0 as mock-eval) without touching `test`.

Usage:
  python upgrades/large4/run_test_eval_cpu.py --out <out_dir> --confirm-single-shot-test
  python upgrades/large4/run_test_eval_cpu.py --out /tmp/smoke_test_cpu --smoke-val-only --limit 20 --seeds 1
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
for _p in (str(REPO / "upgrades"), str(REPO / "upgrades" / "continual"), str(REPO / "upgrades" / "two_agent"), str(REPO / "improved")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from agentrouter_train.routing_utils import load_backbone_latencies, parse_backbone_role  # noqa: E402
from agentrouter_train.text_utils import exact_match, f1_score  # noqa: E402
from ContinualLearning.baselines import FlatLinUCB, StaticRouterBaseline  # noqa: E402
from ContinualLearning.data_loader import load_paper_models_dataset  # noqa: E402
from ContinualLearning.onboarding import compute_inductive_prior, select_stratified_probes  # noqa: E402
from ContinualLearning.reward import compute_label_free_rewards  # noqa: E402
from kg_abstract import ContinualKGMemory  # noqa: E402
from kg_abstract.memory import GLOBAL_NODE  # noqa: E402
from large4.common import (  # noqa: E402
    TASKS,
    agent_id,
    boot_ci,
    fmt_ci,
    load_task_bundle_split,
    majority_vote_pick,
    mbr_pick,
    pct,
    score_arrays,
    summarize_scores,
    write_json,
)
from large4.run_e3_e4 import _normalized_sentence_entity_graph_features, run_h1a  # noqa: E402
from large4.run_e5_ablation import (  # noqa: E402
    CUE_ONLY_NODES,
    GRAPH_ONLY_NODES,
    _attach_ablation_views,
    _corrupt_item,
)
from large4.scorers import (  # noqa: E402
    _fit_predict_listwise_scorer,
    _fit_predict_mse_scorer,
    build_candidate_dataset,
    eval_chosen_seeds,
)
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


def log(msg: str) -> None:
    print(f"[{time.time() - T0:6.1f}s] {msg}", flush=True)


class NoKG:
    usable = False

    def features(self, ranked):
        return [0.0]

    def geometry(self, a, b):
        return NONE


def _slice_bundle(bundle: Dict[str, Any], idx: np.ndarray) -> Dict[str, Any]:
    ix = idx.tolist()
    q9 = bundle["qwen9b"]
    q9_sub = {
        "available": q9["available"],
        "prompts": list(q9["prompts"]),
        "matrix": {k: [v[i] for i in ix] for k, v in q9["matrix"].items()},
        "tokens_in": {k: v[idx] for k, v in q9["tokens_in"].items()},
        "tokens_out": {k: v[idx] for k, v in q9["tokens_out"].items()},
        "audit": q9.get("audit", {}),
    }
    return {
        "task": bundle["task"],
        "split": bundle["split"],
        "lang": bundle["lang"],
        "n": len(ix),
        "qids": [bundle["qids"][i] for i in ix],
        "questions": [bundle["questions"][i] for i in ix],
        "golds": [bundle["golds"][i] for i in ix],
        "groups": [bundle["groups"][i] for i in ix],
        "folds": bundle["folds"][idx],
        "is_yesno": bundle["is_yesno"][idx],
        "llms": bundle["llms"],
        "prompts": bundle["prompts"],
        "matrix": {k: [v[i] for i in ix] for k, v in bundle["matrix"].items()},
        "tokens_in": {k: v[idx] for k, v in bundle["tokens_in"].items()},
        "tokens_out": {k: v[idx] for k, v in bundle["tokens_out"].items()},
        "cut_off": {k: v[idx] for k, v in bundle["cut_off"].items()},
        "qwen9b": q9_sub,
        "audit": bundle["audit"],
    }


def _mask_test_questions(questions: Sequence[dict]) -> List[dict]:
    """Strip gold labels before passing test questions to any feature extractor (anti-leakage)."""
    return [dict(q, gold="") for q in questions]


def _f1_matrix(bundle: Dict[str, Any], agents: Sequence[str]) -> np.ndarray:
    golds = bundle["golds"]
    mat = bundle["matrix"]
    return np.array([[f1_score(mat[a][i], golds[i]) for a in agents] for i in range(bundle["n"])], dtype=np.float64)


def _em_matrix(bundle: Dict[str, Any], agents: Sequence[str]) -> np.ndarray:
    golds = bundle["golds"]
    mat = bundle["matrix"]
    return np.array([[float(exact_match(mat[a][i], golds[i])) for a in agents] for i in range(bundle["n"])], dtype=np.float64)


def _fit_eval_pool(
    b_tr: Dict[str, Any],
    b_te: Dict[str, Any],
    agents: Sequence[str],
    seeds: Sequence[int],
    l2_softmax: float = 15.0,
    keep_answers: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Train Best Single, MSE Scorer, Listwise Scorer strictly on `b_tr`; evaluate ONCE on `b_te`."""
    task = b_te["task"]
    n_tr, n_te = b_tr["n"], b_te["n"]
    golds_te = b_te["golds"]
    groups_te = b_te["groups"]
    is_yn_te = b_te["is_yesno"]

    ans_tr = [[b_tr["matrix"][a][i] for a in agents] for i in range(n_tr)]
    ans_te = [[b_te["matrix"][a][i] for a in agents] for i in range(n_te)]

    # 1. Best Single selected STRICTLY on validation
    tr_f1m = _f1_matrix(b_tr, agents)
    best_j = int(tr_f1m.mean(axis=0).argmax())
    best_agent_name = agents[best_j]
    bs_f1, bs_em = score_arrays(b_te["matrix"][best_agent_name], golds_te)

    # 2. 0-train baselines on test
    mv_preds = [majority_vote_pick(ans_te[i]) for i in range(n_te)]
    mv_f1, mv_em = score_arrays(mv_preds, golds_te)

    mbr_preds = [mbr_pick(ans_te[i], is_yesno=bool(is_yn_te[i])) for i in range(n_te)]
    mbr_f1, mbr_em = score_arrays(mbr_preds, golds_te)

    # 3. Oracle ceiling on test
    te_f1m = _f1_matrix(b_te, agents)
    te_emm = _em_matrix(b_te, agents)
    ceil_f1, ceil_em = te_f1m.max(axis=1), te_emm.max(axis=1)

    # 4. Learned Scorers (fit strictly on b_tr, test golds masked!)
    q_te_masked = _mask_test_questions(b_te["questions"])
    d_mse = build_candidate_dataset(b_tr["questions"], ans_tr, agents, use_rich_interactions=False) + build_candidate_dataset(
        q_te_masked, ans_te, agents, use_rich_interactions=False
    )
    d_lw = build_candidate_dataset(b_tr["questions"], ans_tr, agents, use_rich_interactions=True) + build_candidate_dataset(
        q_te_masked, ans_te, agents, use_rich_interactions=True
    )
    tr_ok = [i for i in range(n_tr) if len(d_mse[i][1]) > 0]
    te_ok = [n_tr + j for j in range(n_te) if len(d_mse[n_tr + j][1]) > 0]

    mse_runs: List[List[str]] = []
    lw_runs: List[List[str]] = []
    for s in seeds:
        pm = _fit_predict_mse_scorer(d_mse, tr_ok, te_ok, seed=int(s))
        pl = _fit_predict_listwise_scorer(d_lw, tr_ok, te_ok, seed=int(s), l2_softmax=l2_softmax)
        mse_p = [""] * n_te
        lw_p = [""] * n_te
        for idx in te_ok:
            j = idx - n_tr
            mse_p[j] = d_mse[idx][1][int(np.argmax(pm[idx]))]
            lw_p[j] = d_lw[idx][1][int(np.argmax(pl[idx]))]
        mse_runs.append(mse_p)
        lw_runs.append(lw_p)

    mse_f1, mse_em = eval_chosen_seeds(mse_runs, golds_te)
    lw_f1, lw_em = eval_chosen_seeds(lw_runs, golds_te)

    summary = {
        "n_agents": len(agents),
        "agents": list(agents),
        "best_single_val_selected": dict(summarize_scores(bs_f1, bs_em, is_yn_te, task), picked_on_val=best_agent_name),
        "majority_vote": summarize_scores(mv_f1, mv_em, is_yn_te, task, ref_f1=bs_f1, groups=groups_te),
        "mbr_f1": summarize_scores(mbr_f1, mbr_em, is_yn_te, task, ref_f1=bs_f1, groups=groups_te),
        "mse_scorer": summarize_scores(mse_f1, mse_em, is_yn_te, task, ref_f1=bs_f1, groups=groups_te),
        "listwise_scorer": summarize_scores(lw_f1, lw_em, is_yn_te, task, ref_f1=bs_f1, groups=groups_te),
        "ceiling": summarize_scores(ceil_f1, ceil_em, is_yn_te, task),
        "comparisons_95ci": {
            "listwise_vs_best_single": boot_ci(lw_f1 - bs_f1, groups_te),
            "listwise_vs_mbr": boot_ci(lw_f1 - mbr_f1, groups_te),
            "listwise_vs_mv": boot_ci(lw_f1 - mv_f1, groups_te),
            "listwise_vs_mse": boot_ci(lw_f1 - mse_f1, groups_te),
        },
    }
    if task == "vimqa" and (~is_yn_te).any():
        mn = ~is_yn_te
        gn = [g for g, keep in zip(groups_te, mn) if keep]
        summary["comparisons_95ci"]["vimqa_non_yesno_listwise_vs_best_single"] = boot_ci((lw_f1 - bs_f1)[mn], gn)
        summary["comparisons_95ci"]["vimqa_non_yesno_listwise_vs_mbr"] = boot_ci((lw_f1 - mbr_f1)[mn], gn)

    if keep_answers is not None:
        keep_answers.update(selector=lw_runs, best_single=list(b_te["matrix"][best_agent_name]), best_single_agent=best_agent_name)
    raw_arrays = {"listwise_f1": lw_f1, "listwise_em": lw_em, "mse_f1": mse_f1, "mbr_f1": mbr_f1, "mv_f1": mv_f1, "best_single_f1": bs_f1}
    return summary, raw_arrays


def _fit_eval_stopping_order(
    b_tr: Dict[str, Any],
    b_te: Dict[str, Any],
    order: Sequence[str],
    latency_map: Dict[str, float],
    prices: Sequence[float],
    cascade_taus: Sequence[float],
    seeds: Sequence[int],
    keep: Optional[Dict[str, Dict[str, list]]] = None,
) -> Dict[str, Any]:
    """`keep`, if given, is filled with the answers, calls and F1 of every question: {policy: {"answers"|"calls"|"f1"|"em": one entry per seed}}.
    Fit ActionRouter stopping policies strictly on `b_tr`; evaluate ONCE on `b_te` with real measured L4 latency."""
    task = b_te["task"]
    n_te = b_te["n"]
    golds_te = b_te["golds"]
    groups_te = b_te["groups"]
    is_yn_te = b_te["is_yesno"]
    order = list(order)
    k_max = len(order)

    def _cost_stats(chosen_steps: np.ndarray) -> Dict[str, Any]:
        calls_per_bb = {parse_backbone_role(order[j])[0]: float(np.mean(chosen_steps > j)) for j in range(k_max)}
        sec = np.array(
            [sum(float(latency_map.get(parse_backbone_role(order[j])[0], 1.5)) for j in range(int(round(c)))) for c in chosen_steps],
            dtype=np.float64,
        )
        # Expected real latency using exact per-backbone call probabilities (exact even when averaged across seeds)
        exp_sec = sum(calls_per_bb[bb] * float(latency_map.get(bb, 1.5)) for bb in calls_per_bb)
        tin = np.array(
            [sum(int(b_te["tokens_in"][order[j]][i]) for j in range(min(k_max, max(1, int(round(c)))))) for i, c in enumerate(chosen_steps)],
            dtype=np.float64,
        )
        tout = np.array(
            [sum(int(b_te["tokens_out"][order[j]][i]) for j in range(min(k_max, max(1, int(round(c)))))) for i, c in enumerate(chosen_steps)],
            dtype=np.float64,
        )
        return {
            "calls": round(float(chosen_steps.mean()), 3),
            "real_sec_per_q": round(float(exp_sec), 4),
            "tokens_in": round(float(tin.mean()), 1),
            "tokens_out": round(float(tout.mean()), 1),
            "calls_by_backbone": {k: round(v, 4) for k, v in calls_per_bb.items()},
        }

    res: Dict[str, Any] = {}
    always_f1: Dict[int, np.ndarray] = {}
    for k in range(1, k_max + 1):
        preds = [mbr_pick([b_te["matrix"][a][i] for a in order[:k]], is_yesno=bool(is_yn_te[i])) for i in range(n_te)]
        f1, em = score_arrays(preds, golds_te)
        always_f1[k] = f1
        res[f"mbr_always_{k}"] = dict(summarize_scores(f1, em, is_yn_te, task), **_cost_stats(np.full(n_te, k, dtype=np.float64)))

    for tau in cascade_taus:
        preds = []
        steps = np.zeros(n_te, dtype=np.float64)
        for i in range(n_te):
            ag = f1_score(b_te["matrix"][order[0]][i], b_te["matrix"][order[1]][i])
            k_use = 2 if (ag >= tau or k_max <= 2) else k_max
            steps[i] = k_use
            preds.append(mbr_pick([b_te["matrix"][a][i] for a in order[:k_use]], is_yesno=bool(is_yn_te[i])))
        f1, em = score_arrays(preds, golds_te)
        entry = summarize_scores(f1, em, is_yn_te, task, ref_f1=always_f1[k_max], groups=groups_te)
        entry.update(_cost_stats(steps))
        res[f"cascade_k2_tau_{tau:g}"] = entry

    tr_items = [
        Item(q["qid"], task, q["question"], q["context"], NoKG(), {a: b_tr["matrix"][a][i] for a in order})
        for i, q in enumerate(b_tr["questions"])
    ]
    te_items = [
        Item(q["qid"], task, q["question"], q["context"], NoKG(), {a: b_te["matrix"][a][i] for a in order})
        for i, q in enumerate(b_te["questions"])
    ]
    reader = StateReader(order)
    actions = Actions(review=False, exchange=False, kg_exchange=False, max_calls=k_max)
    rules = {
        f"scorer_always_{k}": (lambda kk: lambda item, path, geo, allowed: ASK if len(path) < kk else STOP)(k)
        for k in range(1, k_max + 1)
    }

    f1_store: Dict[str, List[np.ndarray]] = {}
    em_store: Dict[str, List[np.ndarray]] = {}
    sp_store: Dict[str, List[np.ndarray]] = {}
    ans_store: Dict[str, List[List[str]]] = {}
    tr_folds = np.array(b_tr["folds"], dtype=int)
    if len(set(tr_folds.tolist())) < 2:
        tr_folds = np.arange(len(tr_items)) % min(5, max(2, len(tr_items)))

    for si in seeds:
        tbl = build_table(reader, tr_items, b_tr["golds"], b_tr["groups"], tr_folds, order, actions, int(si))
        scorer = fit_final_scorer(reader, tr_items, b_tr["golds"], order, actions, int(si))
        for name, rule in rules.items():
            ans_te, sp_te, _ = run_policy(RulePolicy(reader, order, actions, scorer, rule), te_items)
            ans_store.setdefault(name, []).append(list(ans_te))
            f1_a, em_a = score_arrays(ans_te, golds_te)
            f1_store.setdefault(name, []).append(f1_a)
            em_store.setdefault(name, []).append(em_a)
            sp_store.setdefault(name, []).append(np.array(sp_te, dtype=np.float64))
        for price in prices:
            router = ActionRouter(reader, order, actions, "flat", float(price), "lgbm", int(si)).fit(tbl, scorer)
            ans_te, sp_te, _ = run_policy(router, te_items)
            f1_a, em_a = score_arrays(ans_te, golds_te)
            name = f"learned_stop_p_{price:g}"
            ans_store.setdefault(name, []).append(list(ans_te))
            f1_store.setdefault(name, []).append(f1_a)
            em_store.setdefault(name, []).append(em_a)
            sp_store.setdefault(name, []).append(np.array(sp_te, dtype=np.float64))

    if keep is not None:
        for name in f1_store:
            keep[name] = {"answers": ans_store[name], "calls": sp_store[name], "f1": f1_store[name], "em": em_store[name]}

    ref_f1_all = np.mean(f1_store[f"scorer_always_{k_max}"], axis=0)
    for name in f1_store:
        f1_m = np.mean(f1_store[name], axis=0)
        em_m = np.mean(em_store[name], axis=0)
        sp_m = np.mean(sp_store[name], axis=0)
        # Per-backbone exact call rates averaged over seeds
        bb_rates = {
            parse_backbone_role(order[j])[0]: float(np.mean([np.mean(sp > j) for sp in sp_store[name]]))
            for j in range(k_max)
        }
        exp_sec = sum(bb_rates[bb] * float(latency_map.get(bb, 1.5)) for bb in bb_rates)
        cs = _cost_stats(sp_m)
        cs["real_sec_per_q"] = round(float(exp_sec), 4)
        cs["calls_by_backbone"] = {k: round(v, 4) for k, v in bb_rates.items()}
        entry = summarize_scores(f1_m, em_m, is_yn_te, task, ref_f1=ref_f1_all, groups=groups_te)
        entry.update(cs)
        res[name] = entry

    return {"order": order, "policies": res}


def _fit_eval_qwen9b(
    b_tr: Dict[str, Any],
    b_te: Dict[str, Any],
    agents_3x1: Sequence[str],
    seeds: Sequence[int],
    prompt_9b: str = "raw",
    l2_softmax: float = 15.0,
) -> Dict[str, Any]:
    task = b_te["task"]
    if not b_tr["qwen9b"]["available"] or not b_te["qwen9b"]["available"]:
        return {"available": False}
    common_prompts = sorted(set(b_tr["qwen9b"]["prompts"]) & set(b_te["qwen9b"]["prompts"]))
    if prompt_9b in common_prompts:
        chosen_p = prompt_9b
    elif common_prompts:
        chosen_p = common_prompts[0]
    else:
        return {"available": False, "reason": f"no shared prompt between val={b_tr['qwen9b']['prompts']} and test={b_te['qwen9b']['prompts']}"}
    aid_9b = agent_id("qwen3p5_9b", chosen_p)
    if aid_9b not in b_tr["qwen9b"]["matrix"] or aid_9b not in b_te["qwen9b"]["matrix"]:
        return {"available": False, "reason": f"{aid_9b} missing"}

    ext_tr = dict(b_tr, matrix=dict(b_tr["matrix"], **{aid_9b: b_tr["qwen9b"]["matrix"][aid_9b]}))
    ext_te = dict(b_te, matrix=dict(b_te["matrix"], **{aid_9b: b_te["qwen9b"]["matrix"][aid_9b]}))

    f1_9b_tr, _ = score_arrays(ext_tr["matrix"][aid_9b], b_tr["golds"])
    f1_9b_te, em_9b_te = score_arrays(ext_te["matrix"][aid_9b], b_te["golds"])

    aid_20b = agent_id("gpt_oss_20b", "raw")
    aid_7b = agent_id("qwen2p5_7b", "raw")
    # Pick reference single model strictly on validation between Qwen3.5-9B:raw and best 3x1 agent
    cand_refs = [aid_9b] + list(agents_3x1)
    best_ref_aid = max(cand_refs, key=lambda a: float(score_arrays(ext_tr["matrix"][a], b_tr["golds"])[0].mean()))
    ref_f1_te, ref_em_te = score_arrays(ext_te["matrix"][best_ref_aid], b_te["golds"])

    combos = {
        "9b_plus_20b_raw": [aid_9b, aid_20b],
        "9b_plus_20b_plus_7b_raw": [aid_9b, aid_20b, aid_7b],
        "9b_plus_3x1": [aid_9b] + [a for a in agents_3x1 if a != aid_9b],
    }
    combo_out: Dict[str, Any] = {}
    for cname, ags in combos.items():
        summ, raws = _fit_eval_pool(ext_tr, ext_te, ags, seeds=seeds, l2_softmax=l2_softmax)
        lw_f1 = raws["listwise_f1"]
        summ["listwise_vs_val_best_single_ref"] = boot_ci(lw_f1 - ref_f1_te, b_te["groups"])
        summ["listwise_vs_qwen9b_single"] = boot_ci(lw_f1 - f1_9b_te, b_te["groups"])
        if task == "vimqa" and (~b_te["is_yesno"]).any():
            mn = ~b_te["is_yesno"]
            gn = [g for g, keep in zip(b_te["groups"], mn) if keep]
            summ["vimqa_non_yesno_listwise_vs_qwen9b"] = boot_ci((lw_f1 - f1_9b_te)[mn], gn)
        combo_out[cname] = summ

    return {
        "available": True,
        "qwen3p5_9b_agent": aid_9b,
        "qwen3p5_9b_single": summarize_scores(f1_9b_te, em_9b_te, b_te["is_yesno"], task),
        "val_best_single_ref": best_ref_aid,
        "val_best_single_ref_scores": summarize_scores(ref_f1_te, ref_em_te, b_te["is_yesno"], task),
        "combinations": combo_out,
    }


def _eval_h2a_mixed_vi_test(
    b_vm_tr: Dict[str, Any],
    b_vq_tr: Dict[str, Any],
    b_vm_te: Dict[str, Any],
    b_vq_te: Dict[str, Any],
) -> Dict[str, Any]:
    """Train H2a First-Agent Routers on validation Mixed-VI; evaluate ONCE on test Mixed-VI (no n_paras shortcut!)."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.metrics import roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    agents = [agent_id("qwen2p5_7b", "raw"), agent_id("llama3_8b", "raw"), agent_id("gpt_oss_20b", "raw")]
    idx_7b, idx_20b = 0, 2

    def _pack_stream(b1, b2):
        qs, golds, groups, domains, is_yn = [], [], [], [], []
        mat = {a: [] for a in agents}
        for b in (b1, b2):
            for i, q in enumerate(b["questions"]):
                qs.append(q)
                golds.append(b["golds"][i])
                groups.append(f"{b['task']}::{b['groups'][i]}")
                domains.append(b["task"])
                is_yn.append(bool(b["is_yesno"][i]))
                for a in agents:
                    mat[a].append(b["matrix"][a][i])
        f1m = np.array([[f1_score(mat[a][i], golds[i]) for a in agents] for i in range(len(qs))], dtype=np.float64)
        emm = np.array([[float(exact_match(mat[a][i], golds[i])) for a in agents] for i in range(len(qs))], dtype=np.float64)
        topo, fmt = [], []
        for q in qs:
            tf, df = _normalized_sentence_entity_graph_features(q["question"], q["context"])
            topo.append(tf)
            fmt.append(df)
        return {
            "n": len(qs),
            "q_texts": [q["question"] for q in qs],
            "groups": groups,
            "domains": np.array(domains),
            "is_yn": np.array(is_yn, dtype=bool),
            "f1m": f1m,
            "emm": emm,
            "X_topo": np.vstack(topo),
            "X_fmt": np.vstack(fmt),
        }

    tr = _pack_stream(b_vm_tr, b_vq_tr)
    te = _pack_stream(b_vm_te, b_vq_te)

    # Fit each router strictly on validation Mixed-VI
    preds_map: Dict[str, np.ndarray] = {}
    m_fmt = make_pipeline(StandardScaler(), Ridge(alpha=10.0)).fit(tr["X_fmt"], tr["f1m"])
    preds_map["diagnostic_format_only"] = np.argmax(m_fmt.predict(te["X_fmt"]), axis=1)

    m_topo = make_pipeline(StandardScaler(), Ridge(alpha=30.0)).fit(tr["X_topo"], tr["f1m"])
    preds_map["graph_topology_norm"] = np.argmax(m_topo.predict(te["X_topo"]), axis=1)

    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=1200, min_df=2, sublinear_tf=True)
    Xtr_t = vec.fit_transform(tr["q_texts"])
    Xte_t = vec.transform(te["q_texts"])
    m_txt = Ridge(alpha=8.0).fit(Xtr_t, tr["f1m"])
    preds_map["text_only"] = np.argmax(m_txt.predict(Xte_t), axis=1)

    sc = StandardScaler().fit(tr["X_topo"])
    Xtr_c = np.hstack([Xtr_t.toarray(), sc.transform(tr["X_topo"]) * 0.5])
    Xte_c = np.hstack([Xte_t.toarray(), sc.transform(te["X_topo"]) * 0.5])
    m_cmb = Ridge(alpha=15.0).fit(Xtr_c, tr["f1m"])
    preds_map["text_plus_graph"] = np.argmax(m_cmb.predict(Xte_c), axis=1)

    # Best static chosen strictly on validation
    best_static_idx = idx_20b if float(tr["f1m"][:, idx_20b].mean()) >= float(tr["f1m"][:, idx_7b].mean()) else idx_7b
    best_static_name = "static_20b" if best_static_idx == idx_20b else "static_7b"
    best_static_f1 = te["f1m"][:, best_static_idx]

    # Shortcut audit AUC
    y_dom_tr = (tr["domains"] == "vimqa").astype(int)
    y_dom_te = (te["domains"] == "vimqa").astype(int)
    auc_fmt = round(
        float(roc_auc_score(y_dom_te, make_pipeline(StandardScaler(), LogisticRegression(C=1.0)).fit(tr["X_fmt"], y_dom_tr).predict_proba(te["X_fmt"])[:, 1])),
        3,
    ) if len(set(y_dom_te)) == 2 else 0.5
    auc_topo = round(
        float(roc_auc_score(y_dom_te, make_pipeline(StandardScaler(), LogisticRegression(C=1.0)).fit(tr["X_topo"], y_dom_tr).predict_proba(te["X_topo"])[:, 1])),
        3,
    ) if len(set(y_dom_te)) == 2 else 0.5

    m_vm = te["domains"] == "vimqa"
    m_vq = te["domains"] == "viquad"
    m_vm_nyn = m_vm & (~te["is_yn"])
    raw_f1s: Dict[str, np.ndarray] = {}
    methods_out: Dict[str, Any] = {}
    for mname, pk in [
        ("static_20b", np.full(te["n"], idx_20b, dtype=int)),
        ("static_7b", np.full(te["n"], idx_7b, dtype=int)),
        ("diagnostic_format_only", preds_map["diagnostic_format_only"]),
        ("text_only", preds_map["text_only"]),
        ("graph_topology_norm", preds_map["graph_topology_norm"]),
        ("text_plus_graph", preds_map["text_plus_graph"]),
    ]:
        f1_a = te["f1m"][np.arange(te["n"]), pk]
        em_a = te["emm"][np.arange(te["n"]), pk]
        raw_f1s[mname] = f1_a
        methods_out[mname] = {
            "f1": pct(f1_a),
            "em": pct(em_a),
            "vs_best_static_ci": boot_ci(f1_a - best_static_f1, te["groups"]),
            "vimqa_f1": pct(f1_a[m_vm]),
            "vimqa_non_yesno_f1": pct(f1_a[m_vm_nyn]) if m_vm_nyn.any() else 0.0,
            "viquad_f1": pct(f1_a[m_vq]),
            "pick_20b_pct": round(100.0 * float((pk == idx_20b).mean()), 1),
            "pick_7b_pct": round(100.0 * float((pk == idx_7b).mean()), 1),
        }

    return {
        "n_val": tr["n"],
        "n_test": te["n"],
        "best_static_val": best_static_name,
        "oracle_backbone_f1": pct(te["f1m"].max(axis=1)),
        "domain_id_auc_format_only": auc_fmt,
        "domain_id_auc_graph_topo": auc_topo,
        "methods": methods_out,
        "text_vs_best_static_ci": boot_ci(raw_f1s["text_only"] - best_static_f1, te["groups"]),
        "graph_vs_text_ci": boot_ci(raw_f1s["graph_topology_norm"] - raw_f1s["text_only"], te["groups"]),
        "combo_vs_text_ci": boot_ci(raw_f1s["text_plus_graph"] - raw_f1s["text_only"], te["groups"]),
        "combo_vs_best_static_ci": boot_ci(raw_f1s["text_plus_graph"] - best_static_f1, te["groups"]),
    }


def _run_h3_continual_test(
    repo_root: Path,
    models: Sequence[str],
    eps_list: Sequence[float],
    seeds: int,
    smoke_val_only: bool,
    limit: int,
) -> Dict[str, Any]:
    """Warm-start strictly on `validation`; run online Continual streams on `test` (all 6 variants incl. Graph-vs-Cue)."""
    log("H3 Continual: loading validation (warm-start) & eval split ...")
    val_ds, eval_ds = {}, {}
    for t in TASKS:
        v_items = load_paper_models_dataset(t, repo_root=repo_root, split="validation", prompts=("raw",), include_llms=list(models), include_qwen9b=True, limit=limit)
        _attach_ablation_views(v_items)
        if smoke_val_only:
            warm = [it for it in v_items if it["fold"] == 0] or v_items[: max(2, len(v_items) // 3)]
            ev = [it for it in v_items if it["fold"] != 0] or v_items
            val_ds[t], eval_ds[t] = warm, ev
        else:
            e_items = load_paper_models_dataset(t, repo_root=repo_root, split="test", prompts=("raw",), include_llms=list(models), include_qwen9b=True, limit=limit)
            _attach_ablation_views(e_items)
            val_ds[t], eval_ds[t] = v_items, e_items

    # Harmonize Qwen3.5-9B key across EN (reason) and VI (raw) so C2 Cold-Start has 100% coverage on both HotpotQA & ViMQA!
    q9_aid = "BACKBONE::qwen3p5_9b::AGENT::default"
    for _ds_map in (val_ds, eval_ds):
        for _t, _items in _ds_map.items():
            for _it in _items:
                _cands = [a for a in list(_it["answers"].keys()) if "qwen3p5_9b" in a]
                if not _cands:
                    continue
                _pick = next((a for a in _cands if a.endswith("::raw")), _cands[0])
                _it["answers"][q9_aid] = _it["answers"][_pick]
                _it["f1"][q9_aid] = _it["f1"][_pick]
                if _pick in _it.get("tokens", {}):
                    _it["tokens"][q9_aid] = _it["tokens"][_pick]
                for _old in _cands:
                    if _old != q9_aid:
                        _it["answers"].pop(_old, None)
                        _it["f1"].pop(_old, None)

    base_agents = [agent_id(m, "raw") for m in models]
    has_q9_all = any(q9_aid in it["answers"] for it in eval_ds["hotpotqa"]) and any(q9_aid in it["answers"] for it in eval_ds["vimqa"])
    if not has_q9_all:
        q9_aid = None

    def _corrupt_tail(items: List[Dict[str, Any]], bad_aid: str, mode: str, seed: int) -> Tuple[List[Dict[str, Any]], int]:
        rng = random.Random(seed)
        arr = list(items)
        rng.shuffle(arr)
        cut = len(arr) // 2
        out_arr = list(arr[:cut])
        for i in range(cut, len(arr)):
            donor = arr[(i + 7) % len(arr)]["answers"].get(bad_aid, "unknown")
            out_arr.append(_corrupt_item(arr[i], bad_aid, donor, mode))
        return out_arr, cut

    def _c1_vi(s: int):
        rng = random.Random(s)
        a, b = list(eval_ds["vimqa"]), list(eval_ds["viquad"])
        rng.shuffle(a); rng.shuffle(b)
        return {"stream": a + b, "warm": val_ds["vimqa"], "init": base_agents, "inject": None, "probe": None}

    def _c1_en(s: int):
        rng = random.Random(s)
        a, b = list(eval_ds["hotpotqa"]), list(eval_ds["newsqa"])
        rng.shuffle(a); rng.shuffle(b)
        return {"stream": a + b, "warm": val_ds["hotpotqa"], "init": base_agents, "inject": None, "probe": None}

    def _c2_inject(s: int):
        rng = random.Random(s)
        pool = list(eval_ds["hotpotqa"]) + list(eval_ds["vimqa"])
        rng.shuffle(pool)
        t_inj = max(1, len(pool) // 3)
        inj = [a for a in [agent_id("gpt_oss_20b", "raw"), q9_aid] if a]
        return {"stream": pool, "warm": val_ds["hotpotqa"], "init": [agent_id("qwen2p5_7b", "raw"), agent_id("llama3_8b", "raw")], "inject": {t_inj: inj}, "probe": val_ds["vimqa"]}

    def _c3a_dropout(s: int):
        arr, _ = _corrupt_tail(list(eval_ds["hotpotqa"]) + list(eval_ds["vimqa"]), agent_id("gpt_oss_20b", "raw"), "hard_dropout", s)
        return {"stream": arr, "warm": val_ds["hotpotqa"], "init": base_agents, "inject": None, "probe": None}

    def _c3b_silent(s: int):
        arr, _ = _corrupt_tail(list(eval_ds["hotpotqa"]) + list(eval_ds["vimqa"]), agent_id("gpt_oss_20b", "raw"), "silent_degrade", s)
        return {"stream": arr, "warm": val_ds["hotpotqa"], "init": base_agents, "inject": None, "probe": None}

    scenarios = [
        ("C1_VI_DomainFlip_ViMQA_to_ViQuAD", _c1_vi),
        ("C2_ColdStart_Inject_20B_and_9B", _c2_inject),
        ("C3b_SilentDegradation", _c3b_silent),
        ("C1_EN_DomainFlip_Hotpot_to_NewsQA", _c1_en),
        ("C3a_HardDropout_WithFallback", _c3a_dropout),
    ]

    methods = ("static_fallback", "global_beta_0kg", "flat_linucb", "kg_graph_only", "question_cue_only", "kg_abstract_full")
    out_scens: Dict[str, Any] = {}

    for sname, builder in scenarios:
        log(f"H3 Continual: running {sname} ...")
        out_scens[sname] = {}
        for eps in eps_list:
            runs = []
            for si in range(seeds):
                seed = 42 + si
                cfg = builder(seed)
                stream, warm_items, init_agents = cfg["stream"], cfg["warm"], cfg["init"]
                rng_audit = random.Random(seed + 1000)

                static = StaticRouterBaseline(init_agents)
                static.fit_offline([it["f1"] for it in warm_items])
                lin = FlatLinUCB(init_agents, dim=24, alpha_ucb=0.35, decay=0.95)
                lin.warm_start_offline([(it["question"], it["f1"]) for it in warm_items], weight_scale=0.10)

                mems = {
                    "global_beta_0kg": ContinualKGMemory(init_agents, abstract_nodes=[GLOBAL_NODE], decay=0.95, gamma=0.30, global_weight=1.0, strategy="ucb", seed=seed),
                    "kg_graph_only": ContinualKGMemory(init_agents, abstract_nodes=GRAPH_ONLY_NODES, decay=0.95, gamma=0.30, global_weight=0.35, strategy="ucb", seed=seed),
                    "question_cue_only": ContinualKGMemory(init_agents, abstract_nodes=CUE_ONLY_NODES, decay=0.95, gamma=0.30, global_weight=0.35, strategy="ucb", seed=seed),
                    "kg_abstract_full": ContinualKGMemory(init_agents, decay=0.95, gamma=0.30, global_weight=0.35, strategy="ucb", seed=seed),
                }
                nkey = {
                    "global_beta_0kg": lambda it: {GLOBAL_NODE: 1.0},
                    "kg_graph_only": lambda it: it["nodes_graph_only"],
                    "question_cue_only": lambda it: it["nodes_cue_only"],
                    "kg_abstract_full": lambda it: it["nodes_full"],
                }
                for mk, mem in mems.items():
                    mem.warm_start_offline([(nkey[mk](it), it["f1"]) for it in warm_items], weight_scale=0.15)

                active_pool = list(init_agents)
                f1_m: Dict[str, List[float]] = {m: [] for m in methods}
                c_m: Dict[str, List[float]] = {m: [] for m in methods}
                groups = [it["group"] for it in stream]
                vi_nyn = np.array([(it["dataset"] == "vimqa" and not it.get("is_yesno", False)) for it in stream], dtype=bool)
                probes = select_stratified_probes(cfg["probe"], n_probes=20) if cfg["probe"] else []

                for t, it in enumerate(stream):
                    if cfg["inject"] and t in cfg["inject"]:
                        for na in cfg["inject"][t]:
                            if na not in active_pool:
                                active_pool.append(na)
                                lin.register_agent(na)
                                for mk, mem in mems.items():
                                    prior = compute_inductive_prior(na, mem)
                                    mem.register_agent(na, prior_by_node=prior)
                                    pw = 0.35
                                    for pi in probes:
                                        if na in pi["f1"]:
                                            pr = compute_label_free_rewards([na], pi["answers"], pi["entity_names"], pi["reading"], is_yesno=pi.get("is_yesno", False)).get(na, 0.0)
                                            an_p = nkey[mk](pi)
                                            for c_node, w_node in an_p.items():
                                                mem.alpha[na][c_node] = mem.alpha[na].get(c_node, mem.alpha0) + pw * w_node * pr
                                                mem.beta[na][c_node] = mem.beta[na].get(c_node, mem.beta0) + pw * w_node * (1.0 - pr)
                                            if mem.global_weight > 0.0 and GLOBAL_NODE not in an_p:
                                                mem.alpha[na][GLOBAL_NODE] = mem.alpha[na].get(GLOBAL_NODE, mem.alpha0) + pw * pr
                                                mem.beta[na][GLOBAL_NODE] = mem.beta[na].get(GLOBAL_NODE, mem.beta0) + pw * (1.0 - pr)
                                for pi in probes:
                                    if na in pi["f1"]:
                                        pr = compute_label_free_rewards([na], pi["answers"], pi["entity_names"], pi["reading"], is_yesno=pi.get("is_yesno", False)).get(na, 0.0)
                                        lin.update(pi["question"], na, pr)

                    do_audit = (rng_audit.random() < eps) and (len(active_pool) >= 2)
                    cands = [a for a in active_pool if a in it["answers"]]
                    if not cands:
                        continue

                    def _exec(rk: List[str]) -> Tuple[float, float, Dict[str, float]]:
                        ch = rk[0]
                        if not str(it["answers"].get(ch, "")).strip() and len(rk) > 1:
                            fb = rk[1]
                            rfb = compute_label_free_rewards([fb], it["answers"], it["entity_names"], it["reading"], is_yesno=it.get("is_yesno", False)).get(fb, 0.0)
                            return it["f1"].get(fb, 0.0), 2.0, {ch: 0.0, fb: rfb}
                        fv = it["f1"].get(ch, 0.0)
                        if do_audit and len(rk) > 1:
                            peers = rk[: min(3, len(rk))]
                            ans_sub = {a: it["answers"].get(a, "") for a in peers}
                            rm = compute_label_free_rewards([ch, rk[1]], ans_sub, it["entity_names"], it["reading"], is_yesno=it.get("is_yesno", False))
                            return fv, float(len(peers)), rm
                        rlf = compute_label_free_rewards([ch], it["answers"], it["entity_names"], it["reading"], is_yesno=it.get("is_yesno", False)).get(ch, 0.0)
                        return fv, 1.0, {ch: rlf}

                    st_rk = [a for a, _ in static.select_top_k(len(static.agent_ids)) if a in cands] or list(cands)
                    fv, cv, _ = _exec(st_rk)
                    f1_m["static_fallback"].append(fv); c_m["static_fallback"].append(cv)

                    ln_rk = [a for a, _ in lin.select_top_k(it["question"], k=len(cands), explore=True) if a in cands] or list(cands)
                    fv, cv, rv = _exec(ln_rk)
                    for au, rval in rv.items():
                        lin.update(it["question"], au, rval)
                    f1_m["flat_linucb"].append(fv); c_m["flat_linucb"].append(cv)

                    for mk, mem in mems.items():
                        an = nkey[mk](it)
                        rk = [a for a, _, _, _ in mem.select_top_k(an, k=len(cands), candidate_agents=cands, explore=True)]
                        fv, cv, rv = _exec(rk)
                        for au, rval in rv.items():
                            mem.update(au, an, rval, apply_decay=True)
                        f1_m[mk].append(fv); c_m[mk].append(cv)

                rec_run = {}
                for m in methods:
                    arr = np.array(f1_m[m], dtype=np.float64)
                    rec_run[m] = {
                        "f1_arr": arr,
                        "groups": groups,
                        "f1": pct(arr),
                        "calls": round(float(np.mean(c_m[m])), 3),
                        "vimqa_non_yesno_f1": pct(arr[vi_nyn]) if vi_nyn.any() else None,
                    }
                runs.append(rec_run)

            agg: Dict[str, Any] = {}
            for m in methods:
                e = {
                    "f1_mean": round(float(np.mean([r[m]["f1"] for r in runs])), 2),
                    "f1_std": round(float(np.std([r[m]["f1"] for r in runs])), 2),
                    "calls_mean": round(float(np.mean([r[m]["calls"] for r in runs])), 3),
                }
                if runs[0][m]["vimqa_non_yesno_f1"] is not None:
                    e["vimqa_non_yesno_f1_mean"] = round(float(np.mean([r[m]["vimqa_non_yesno_f1"] for r in runs])), 2)
                agg[m] = e

            all_g = [f"s{si}::{g}" for si, r in enumerate(runs) for g in r["kg_abstract_full"]["groups"]]
            agg["comparisons_95ci"] = {
                "full_minus_global": boot_ci([x for r in runs for x in (r["kg_abstract_full"]["f1_arr"] - r["global_beta_0kg"]["f1_arr"]).tolist()], all_g),
                "full_minus_static": boot_ci([x for r in runs for x in (r["kg_abstract_full"]["f1_arr"] - r["static_fallback"]["f1_arr"]).tolist()], all_g),
                "graph_only_minus_global": boot_ci([x for r in runs for x in (r["kg_graph_only"]["f1_arr"] - r["global_beta_0kg"]["f1_arr"]).tolist()], all_g),
                "cue_only_minus_global": boot_ci([x for r in runs for x in (r["question_cue_only"]["f1_arr"] - r["global_beta_0kg"]["f1_arr"]).tolist()], all_g),
                "full_minus_cue_only": boot_ci([x for r in runs for x in (r["kg_abstract_full"]["f1_arr"] - r["question_cue_only"]["f1_arr"]).tolist()], all_g),
            }
            out_scens[sname][f"label_free__eps_{eps:g}"] = agg
    return out_scens


def _render_cpu_report(res: Dict[str, Any]) -> str:
    L = [
        "# Large-4 Step 4B — Single-Shot Test Evaluation Report (Kaggle CPU)",
        "",
        f"- Config: `{res['meta']['config_version']}` | Split evaluated: `{res['meta']['eval_split']}` | Total test questions: `{res['meta']['total_eval_questions']}`",
        "",
        "## 1. Axis 1 — Full B-Lite Pool (`3x3` = 9 calls, 0 KG-LLM) & Aggregators",
        "",
        "| Dataset | n | Best Single (val-sel) | Majority Vote | MBR F1 (0-train) | Listwise Scorer | EM | Listwise vs Best (95% CI) | Listwise vs MBR (95% CI) | Oracle |",
        "| :-- | --: | --: | --: | --: | --: | --: | :-- | :-- | --: |",
    ]
    for t, tv in res["axis1"]["tasks"].items():
        p = tv["pools"]["3x3_blite"]
        c = p["comparisons_95ci"]
        L.append(
            f"| {t} | {tv['n_eval']} | {p['best_single_val_selected']['f1']} | {p['majority_vote']['f1']} | "
            f"{p['mbr_f1']['f1']} | **{p['listwise_scorer']['f1']}** | {p['listwise_scorer']['em']} | "
            f"{fmt_ci(c['listwise_vs_best_single'])} | {fmt_ci(c['listwise_vs_mbr'])} | {p['ceiling']['f1']} |"
        )
        if t == "vimqa" and "non_yesno" in p["listwise_scorer"]:
            L.append(
                f"| └─ *vimqa (Non-Y/N)* | {p['listwise_scorer']['non_yesno']['n']} | {p['best_single_val_selected']['non_yesno']['f1']} | "
                f"{p['majority_vote']['non_yesno']['f1']} | {p['mbr_f1']['non_yesno']['f1']} | **{p['listwise_scorer']['non_yesno']['f1']}** | "
                f"{p['listwise_scorer']['non_yesno']['em']} | {fmt_ci(c['vimqa_non_yesno_listwise_vs_best_single'])} | "
                f"{fmt_ci(c['vimqa_non_yesno_listwise_vs_mbr'])} | {p['ceiling']['non_yesno']['f1']} |"
            )

    L += [
        "",
        "## 2. Axis 1 — Frozen Online Early Stopping (`Learned Stop p=0.005`, Real L4 `s/q`)",
        "",
        "| Dataset | Frozen Order | F1 | EM | Calls/q | Real s/q | Δ vs k=3 (95% CI) | 0-train Cascade (τ=0.85) |",
        "| :-- | :-- | --: | --: | --: | --: | :-- | :-- |",
    ]
    for t, tv in res["axis1"]["tasks"].items():
        dk = tv["stopping"]["default_order_key"]
        pols = tv["stopping"][dk]["policies"]
        ls = pols["learned_stop_p_0.005"]
        cs = pols["cascade_k2_tau_0.85"]
        L.append(
            f"| {t} | `{dk}` | **{ls['f1']}** | {ls['em']} | {ls['calls']} | {ls['real_sec_per_q']}s | "
            f"{fmt_ci(ls['diff_ci'])} | {cs['f1']} ({cs['calls']}c, {cs['real_sec_per_q']}s) |"
        )
        if t == "vimqa" and "non_yesno" in ls:
            L.append(f"| └─ *vimqa (Non-Y/N)* | `{dk}` | **{ls['non_yesno']['f1']}** | {ls['non_yesno']['em']} | {ls['calls']} | {ls['real_sec_per_q']}s | {fmt_ci(ls['non_yesno']['diff_ci'])} | {cs['non_yesno']['f1']} |")

    L += [
        "",
        "## 3. Axis 1 Extension — Plug-and-Play `+ Qwen3.5-9B` (0 Extra GPU)",
        "",
        "| Dataset | Qwen3.5-9B (1c) | `9B+20B+7B` Listwise | `9B+3x1` Listwise | Best Combo vs 9B (95% CI) | ViMQA Non-Y/N |",
        "| :-- | --: | --: | --: | :-- | :-- |",
    ]
    for t, tv in res["axis1"]["tasks"].items():
        q9 = tv["qwen9b"]
        if not q9.get("available"):
            continue
        c3 = q9["combinations"]["9b_plus_20b_plus_7b_raw"]
        c4 = q9["combinations"]["9b_plus_3x1"]
        best_c = c4 if c4["listwise_scorer"]["f1"] >= c3["listwise_scorer"]["f1"] else c3
        nyn = f"9B={q9['qwen3p5_9b_single']['non_yesno']['f1']} -> {best_c['listwise_scorer']['non_yesno']['f1']} ({fmt_ci(best_c['vimqa_non_yesno_listwise_vs_qwen9b'])})" if t == "vimqa" and "non_yesno" in best_c["listwise_scorer"] else "-"
        L.append(
            f"| {t} ({q9['qwen3p5_9b_agent'].split('::')[-1]}) | {q9['qwen3p5_9b_single']['f1']} | {c3['listwise_scorer']['f1']} | {c4['listwise_scorer']['f1']} | "
            f"{fmt_ci(best_c['listwise_vs_qwen9b_single'])} | {nyn} |"
        )

    L += ["", "## 4. Axis 2 — Passed Branches on Test (`H1a`, `H2a Mixed-VI`, `H3 Continual`)", ""]
    if res["axis2"].get("h1a"):
        L += ["### H1a — Paragraph-Entity PPR Context Isolation", ""]
        for t, hv in res["axis2"]["h1a"].items():
            b4 = hv["budget_4000"]
            m = b4["modes"]
            L.append(
                f"- **{t} @4k** (multi-para={b4['n_multi_para']}): `tfidf` {m['tfidf_only']['gold_span_kept_pct']}% | "
                f"`tfidf+inq` {m['tfidf_in_question']['gold_span_kept_pct']}% | `ppr_no_inq` {m['ppr_no_inq']['gold_span_kept_pct']}% | "
                f"**`full_ppr` {m['full_ppr']['gold_span_kept_pct']}%** (`full - inq`: {fmt_ci(b4['deltas_95ci']['full_ppr_minus_inq'])})"
            )
        L += [""]

    if res["axis2"].get("h2a_mixed_vi"):
        h2 = res["axis2"]["h2a_mixed_vi"]
        L += [
            f"### H2a — Mixed-VI First-Agent Routing (n={h2['n_test']}, AUC fmt={h2['domain_id_auc_format_only']}, topo={h2['domain_id_auc_graph_topo']})",
            "",
            "| Method | F1 | EM | vs Best Static (95% CI) | ViMQA (Non-Y/N) | ViQuAD | 20B% | 7B% |",
            "| :-- | --: | --: | :-- | :-- | --: | --: | --: |",
        ]
        for mn, mv in h2["methods"].items():
            L.append(
                f"| {mn} | {mv['f1']} | {mv['em']} | {fmt_ci(mv['vs_best_static_ci'])} | "
                f"{mv['vimqa_f1']} ({mv['vimqa_non_yesno_f1']}) | {mv['viquad_f1']} | {mv['pick_20b_pct']}% | {mv['pick_7b_pct']}% |"
            )
        L += [f"- `Graph - Text`: {fmt_ci(h2['graph_vs_text_ci'])} | `Combo - Text`: {fmt_ci(h2['combo_vs_text_ci'])}", ""]

    if res["axis2"].get("h3_continual"):
        L += ["### H3 — Continual Learning (`Label-Free`, 5 seeds, incl. Graph-vs-Cue Ablation)", ""]
        for sc, by_eps in res["axis2"]["h3_continual"].items():
            L += [
                f"#### {sc}",
                "",
                "| ε | Static (FB) | Global (0-KG) | LinUCB | Graph-Only | Cue-Only | Full KG-Abs | Full - Global | Full - Static | Full - Cue |",
                "| --: | --: | --: | --: | --: | --: | --: | :-- | :-- | :-- |",
            ]
            for ek, sv in by_eps.items():
                eps_s = ek.split("__eps_")[-1]
                c = sv["comparisons_95ci"]
                L.append(
                    f"| {eps_s} | {sv['static_fallback']['f1_mean']} | {sv['global_beta_0kg']['f1_mean']} | "
                    f"{sv['flat_linucb']['f1_mean']} | {sv['kg_graph_only']['f1_mean']} | {sv['question_cue_only']['f1_mean']} | "
                    f"**{sv['kg_abstract_full']['f1_mean']}** | {fmt_ci(c['full_minus_global'])} | {fmt_ci(c['full_minus_static'])} | {fmt_ci(c['full_minus_cue_only'])} |"
                )
            L += [""]
    return "\n".join(L) + "\n"


def _run_rows_7_8(bundles_tr, bundles_te, cfg, models, prompts, seeds, l2_softmax, telemetry, out_dir, smoke) -> None:
    """
    Rows 7 (selector, 9 answers) and 8 (selector with early stop) of the paper's table, with the frozen settings.
    Saves every question's answer, F1 and number of calls, so that intervals and the error analysis need no new run.
    """
    price = float(cfg["axis1_stopping"]["price_p"])
    router_file = REPO / "results/large_model/two_axis/step4b_t4/out/test_formula_fixed_per_q.npz"
    router = np.load(router_file) if router_file.exists() and not smoke else {}
    out: Dict[str, Any] = {"meta": {"seeds": list(seeds), "price": price, "smoke": bool(smoke)}, "tasks": {}}
    rows: List[Dict[str, Any]] = []
    for task, b_te in bundles_te.items():
        b_tr = bundles_tr[task]
        log(f"[{task}] rows 7 and 8 (val={b_tr['n']} -> eval={b_te['n']}) ...")
        answers: Dict[str, Any] = {}
        pool, raw = _fit_eval_pool(b_tr, b_te, [agent_id(m, p) for m in models for p in prompts], seeds=seeds, l2_softmax=l2_softmax, keep_answers=answers)
        key = cfg["axis1_stopping"]["default_order_by_task"][task]
        kind, source = key.rsplit("_", 1)
        by_llm = {parse_backbone_role(a)[0]: a for a in cfg["pool_b_lite"]["task_3x1_agents"][task]} if source == "3x1" else {m: agent_id(m, "raw") for m in models}
        first = ("gpt_oss_20b", "qwen2p5_7b", "llama3_8b") if kind == "strong_first" else ("qwen2p5_7b", "llama3_8b", "gpt_oss_20b")
        latency, _ = load_backbone_latencies(telemetry, lang=b_te["lang"])
        keep: Dict[str, Dict[str, list]] = {}
        stop = _fit_eval_stopping_order(b_tr, b_te, [by_llm[m] for m in first], latency, [price], [], seeds, keep=keep)
        early, three = keep[f"learned_stop_p_{price:g}"], keep["scorer_always_3"]
        f1 = {"single": raw["best_single_f1"], "selector": raw["listwise_f1"], "early_stop": np.mean(early["f1"], axis=0), "always_3": np.mean(three["f1"], axis=0)}
        if f"{task}__K9__f1" in router and len(router[f"{task}__K9__f1"]) == b_te["n"]:
            f1["router"] = router[f"{task}__K9__f1"]
        pairs = [("early_stop", x) for x in ("single", "router", "always_3", "selector")] + [("selector", x) for x in ("single", "router")]
        yn = b_te["is_yesno"]
        groups = np.array(b_te["groups"])
        slices = {"all": np.ones(b_te["n"], bool)}
        if task == "vimqa":
            slices.update(yes_no=yn, not_yes_no=~yn)
        rec = {"n": b_te["n"], "order": stop["order"], "best_single_agent": answers["best_single_agent"], "calls": float(np.mean(early["calls"])),
               "calls_share": {str(k): float(np.mean(np.array(early["calls"]) == k)) for k in (1, 2, 3)},
               "f1": {s: {k: pct(v[m]) for k, v in f1.items()} for s, m in slices.items() if m.any()},
               "diff_95ci": {s: {f"{a}_minus_{b}": boot_ci((f1[a] - f1[b])[m], groups[m]) for a, b in pairs if b in f1} for s, m in slices.items() if m.any()},
               "ceiling_9": pool["ceiling"]["f1"]}
        out["tasks"][task] = rec
        for i, qid in enumerate(b_te["qids"]):
            row = {"task": task, "qid": qid, "group": b_te["groups"][i], "is_yesno": bool(yn[i]), "single_answer": answers["best_single"][i],
                   **{f"{k}_f1": float(v[i]) for k, v in f1.items()}}
            for j, s in enumerate(seeds):
                row.update({f"selector_answer_s{s}": answers["selector"][j][i], f"early_answer_s{s}": early["answers"][j][i], f"early_calls_s{s}": int(early["calls"][j][i])})
            rows.append(row)
        write_json(out, out_dir / "rows_7_8_results.json")
        import pandas as pd
        pd.DataFrame(rows).to_parquet(out_dir / "rows_7_8_per_question.parquet", index=False)
        log(f"[{task}] F1 {rec['f1']['all']} | calls {rec['calls']:.3f}")
    lines = ["# Rows 7 and 8: selector and selector with early stop", "", "| Dataset | Questions | Single | Router | Selector (9) | Early stop | Calls |", "|:--|:--|--:|--:|--:|--:|--:|"]
    for t, r in out["tasks"].items():
        for s, v in r["f1"].items():
            lines.append(f"| {t} | {s} | {v['single']} | {v.get('router', '-')} | {v['selector']} | {v['early_stop']} | {r['calls']:.2f} |")
    lines += ["", "| Dataset | Questions | Difference | F1 [95% interval] |", "|:--|:--|:--|:--|"]
    lines += [f"| {t} | {s} | {k.replace('_minus_', ' - ')} | {fmt_ci(v)} |" for t, r in out["tasks"].items() for s, d in r["diff_95ci"].items() for k, v in d.items()]
    (out_dir / "rows_7_8_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log("DONE rows 7 and 8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows-7-8", action="store_true", help="Only the 9-answer selector and the frozen early stop, saved per question")
    ap.add_argument("--repo", default=str(REPO))
    ap.add_argument("--config", default=str(REPO / "results/large_model/two_axis/frozen_large4_config.json"))
    ap.add_argument("--telemetry", default=str(REPO / "results/large_model/two_axis/telemetry_large4.json"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--tasks", default=",".join(TASKS))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seeds", type=int, default=0, help="Override seed count (0 = use frozen config)")
    ap.add_argument("--confirm-single-shot-test", action="store_true")
    ap.add_argument("--smoke-val-only", action="store_true")
    args = ap.parse_args()

    if not args.smoke_val_only and not args.confirm_single_shot_test:
        raise SystemExit("REFUSED: pass --confirm-single-shot-test for Step 4B single-shot test, or --smoke-val-only for validation smoke test.")

    repo_root = Path(args.repo)
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]

    models = list(cfg["pool_b_lite"]["models"])
    prompts = list(cfg["pool_b_lite"]["prompts"])
    agg_seeds = list(range(args.seeds)) if args.seeds > 0 else list(cfg["axis1_aggregator"]["primary"]["seeds"])
    l2_soft = float(cfg["axis1_aggregator"]["primary"]["l2_softmax"])
    h3_seeds = args.seeds if args.seeds > 0 else int(cfg["axis2_test_branches"]["h3_continual"]["seeds"])
    prices = list(cfg["axis1_stopping"]["pareto_prices"])
    cascade_taus = [0.7, float(cfg["axis1_stopping"]["zero_train_cascade"]["tau"])]

    bundles_tr: Dict[str, Any] = {}
    bundles_te: Dict[str, Any] = {}
    for task in tasks:
        if args.smoke_val_only:
            full_v = load_task_bundle_split(task, repo_root=repo_root, split="validation", models=models, prompts=prompts, include_qwen9b=True, limit=args.limit)
            f0 = np.where(full_v["folds"] == 0)[0]
            frest = np.where(full_v["folds"] != 0)[0]
            if len(f0) == 0 or len(frest) == 0:
                cut = max(2, full_v["n"] // 2)
                frest, f0 = np.arange(0, cut), np.arange(cut, full_v["n"])
            bundles_tr[task] = _slice_bundle(full_v, frest)
            bundles_te[task] = _slice_bundle(full_v, f0)
        else:
            bundles_tr[task] = load_task_bundle_split(task, repo_root=repo_root, split="validation", models=models, prompts=prompts, include_qwen9b=True, limit=args.limit)
            bundles_te[task] = load_task_bundle_split(task, repo_root=repo_root, split="test", allow_test=True, models=models, prompts=prompts, include_qwen9b=True, limit=args.limit)

    if args.rows_7_8:
        _run_rows_7_8(bundles_tr, bundles_te, cfg, models, prompts, agg_seeds, l2_soft, args.telemetry, out_dir, args.smoke_val_only)
        return

    total_eval_q = sum(b["n"] for b in bundles_te.values())
    results: Dict[str, Any] = {
        "meta": {
            "config_version": cfg["version"],
            "eval_split": "smoke_val_fold0" if args.smoke_val_only else "test",
            "models": models,
            "prompts": prompts,
            "total_eval_questions": int(total_eval_q),
            "telemetry_path": args.telemetry,
        },
        "axis1": {"tasks": {}},
        "axis2": {},
    }
    per_q_arrays: Dict[str, np.ndarray] = {}

    # ================= AXIS 1 =================
    for task in tasks:
        b_tr, b_te = bundles_tr[task], bundles_te[task]
        latency_map, _ = load_backbone_latencies(args.telemetry, lang=b_te["lang"])
        log(f"[{task}] Axis 1: evaluating frozen B-Lite pools (val={b_tr['n']} -> eval={b_te['n']}) ...")

        agents_3x3 = [agent_id(m, p) for m in models for p in prompts]
        agents_3x2 = [agent_id(m, p) for m in models for p in cfg["pool_b_lite"]["task_3x2_prompts"][task]]
        agents_3x1 = list(cfg["pool_b_lite"]["task_3x1_agents"][task])
        agents_3raw = [agent_id(m, "raw") for m in models]

        # Per-agent standalone table on test
        per_agent = {}
        for a in agents_3x3:
            af1, aem = score_arrays(b_te["matrix"][a], b_te["golds"])
            per_agent[a] = summarize_scores(af1, aem, b_te["is_yesno"], task)

        p3x3, raw3x3 = _fit_eval_pool(b_tr, b_te, agents_3x3, seeds=agg_seeds, l2_softmax=l2_soft)
        p3x2, _ = _fit_eval_pool(b_tr, b_te, agents_3x2, seeds=agg_seeds, l2_softmax=l2_soft)
        p3x1, _ = _fit_eval_pool(b_tr, b_te, agents_3x1, seeds=agg_seeds, l2_softmax=l2_soft)
        p3raw, _ = _fit_eval_pool(b_tr, b_te, agents_3raw, seeds=agg_seeds, l2_softmax=l2_soft)

        for k_arr, arr in raw3x3.items():
            per_q_arrays[f"{task}__3x3__{k_arr}"] = arr
        per_q_arrays[f"{task}__is_yesno"] = b_te["is_yesno"].astype(np.int8)
        per_q_arrays[f"{task}__groups"] = np.array(b_te["groups"], dtype=object)

        # Stopping orders (both Strong-First and Fast-First on 3raw & 3x1)
        by_bb_3x1 = {parse_backbone_role(a)[0]: a for a in agents_3x1}
        sf_3raw = [agent_id("gpt_oss_20b", "raw"), agent_id("qwen2p5_7b", "raw"), agent_id("llama3_8b", "raw")]
        ff_3raw = [agent_id("qwen2p5_7b", "raw"), agent_id("llama3_8b", "raw"), agent_id("gpt_oss_20b", "raw")]
        sf_3x1 = [by_bb_3x1["gpt_oss_20b"], by_bb_3x1["qwen2p5_7b"], by_bb_3x1["llama3_8b"]]
        ff_3x1 = [by_bb_3x1["qwen2p5_7b"], by_bb_3x1["llama3_8b"], by_bb_3x1["gpt_oss_20b"]]

        log(f"[{task}] Axis 1: evaluating stopping orders & real-latency Pareto ...")
        stopping = {
            "default_order_key": cfg["axis1_stopping"]["default_order_by_task"][task],
            "strong_first_3raw": _fit_eval_stopping_order(b_tr, b_te, sf_3raw, latency_map, prices, cascade_taus, agg_seeds),
            "fast_first_3raw": _fit_eval_stopping_order(b_tr, b_te, ff_3raw, latency_map, prices, cascade_taus, agg_seeds),
            "strong_first_3x1": _fit_eval_stopping_order(b_tr, b_te, sf_3x1, latency_map, prices, cascade_taus, agg_seeds),
            "fast_first_3x1": _fit_eval_stopping_order(b_tr, b_te, ff_3x1, latency_map, prices, cascade_taus, agg_seeds),
        }

        log(f"[{task}] Axis 1: evaluating + Qwen3.5-9B ...")
        q9_res = _fit_eval_qwen9b(
            b_tr, b_te, agents_3x1, seeds=agg_seeds,
            prompt_9b=cfg["axis1_aggregator"]["qwen3p5_9b_extension"]["prompt"],
            l2_softmax=l2_soft,
        )

        results["axis1"]["tasks"][task] = {
            "n_val": b_tr["n"],
            "n_eval": b_te["n"],
            "audit": b_te["audit"],
            "per_agent_3x3": per_agent,
            "pools": {
                "3x3_blite": p3x3,
                "3x2_task_matched": p3x2,
                "3x1_task_matched": p3x1,
                "3raw": p3raw,
            },
            "stopping": stopping,
            "qwen9b": q9_res,
        }
        write_json(results, out_dir / "test_cpu_results.json")

    # ================= AXIS 2 (PASSED BRANCHES ONLY) =================
    if cfg["axis2_test_branches"].get("h1a_ppr_context_audit"):
        results["axis2"]["h1a"] = {}
        for t in ("hotpotqa", "vimqa"):
            if t in bundles_te:
                results["axis2"]["h1a"][t] = run_h1a(bundles_te[t])

    if cfg["axis2_test_branches"]["h2a_mixed_vi_routing"]["enabled"] and "vimqa" in bundles_te and "viquad" in bundles_te:
        log("Axis 2 H2a: evaluating Mixed-VI First-Agent Routing ...")
        results["axis2"]["h2a_mixed_vi"] = _eval_h2a_mixed_vi_test(
            bundles_tr["vimqa"], bundles_tr["viquad"], bundles_te["vimqa"], bundles_te["viquad"]
        )

    if cfg["axis2_test_branches"]["h3_continual"]["enabled"] and set(TASKS).issubset(bundles_te.keys()):
        results["axis2"]["h3_continual"] = _run_h3_continual_test(
            repo_root=repo_root,
            models=models,
            eps_list=cfg["axis2_test_branches"]["h3_continual"]["eps_audit"],
            seeds=h3_seeds,
            smoke_val_only=args.smoke_val_only,
            limit=args.limit,
        )

    write_json(results, out_dir / "test_cpu_results.json")
    np.savez_compressed(out_dir / "test_cpu_per_q.npz", **per_q_arrays)
    (out_dir / "test_cpu_report.md").write_text(_render_cpu_report(results), encoding="utf-8")
    log("DONE Step 4B CPU single-shot evaluation")


if __name__ == "__main__":
    main()
