# -*- coding: utf-8 -*-
"""
Step 4B (Kaggle GPU T4 ~10 min) — Single-Shot Test Baseline:
AgentRouter Zero-LLM KG (`SPECS["formula_fixed"]`, 0 call KG-LLM) on the FROZEN B-Lite 3x3 pool (9 agents).

Zero-leakage protocol:
  - Trains 3 seeds (42, 43, 44) x 5 folds (= 15 routers in parallel via `RouterGroup`) STRICTLY on `validation`
    using inner train/val splits from `folds.csv` (never sees `test` labels or test answers!).
  - Evaluates ONCE on all 6,699 `test` questions by averaging predicted agent probabilities across the 15 routers.
  - Reports K=9 (full B-Lite), K=5, K=3 (`F1`, `EM`, ViMQA `Non-Yes/No`), and saves per-question arrays
    so `merge_test_final.py` can compute paired cluster bootstrap 95% CIs against `Listwise Scorer`.

Guardrails:
  - Requires `--confirm-single-shot-test` to touch `split="test"`.
  - Use `--smoke-val-only` to validate 100% of the pipeline on `validation` fold 0 without ever touching `test`.

Usage:
  python upgrades/large4/run_test_formula_fixed_t4.py --out <out_dir> --confirm-single-shot-test
  python upgrades/large4/run_test_formula_fixed_t4.py --out /tmp/smoke_t4 --smoke-val-only --limit 16
"""
from __future__ import annotations

import pyarrow  # noqa: F401  (import before torch)

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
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
from graph_build.agents import STRATEGY_TEMPLATES, expand_agents  # noqa: E402
from graph_build.builders import build_graph_qa  # noqa: E402
from graph_build.pyg_utils import embed_nodes, to_hetero  # noqa: E402
from large4.common import (  # noqa: E402
    TASKS,
    agent_id,
    load_task_bundle_split,
    pct,
    summarize_scores,
    write_json,
)

T0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.time() - T0:6.1f}s] {msg}", flush=True)


def _vote_per_q(
    probs: np.ndarray,
    matrix: Dict[str, List[str]],
    agent_ids: Sequence[str],
    golds: Sequence[str],
    k: int,
) -> Tuple[np.ndarray, np.ndarray]:
    n = len(golds)
    f1s = np.zeros(n, dtype=np.float64)
    ems = np.zeros(n, dtype=np.float64)
    for i in range(n):
        p = probs[i]
        order = sorted(range(len(agent_ids)), key=lambda j: (-float(p[j]), j))[: min(k, len(agent_ids))]
        buckets: Dict[str, float] = defaultdict(float)
        raw_c: Dict[str, Counter] = defaultdict(Counter)
        for j in order:
            ans = str(matrix[agent_ids[j]][i] or "").strip()
            key = canon_for_match(ans)
            if not key or key in INVALID_VOTE_ANSWERS:
                continue
            buckets[key] += max(float(p[j]), 1e-9)
            raw_c[key][ans] += 1
        pred = raw_c[max(buckets, key=buckets.get)].most_common(1)[0][0] if buckets else ""
        f1s[i] = f1_score(pred, golds[i])
        ems[i] = float(exact_match(pred, golds[i]))
    return f1s, ems


def _build_zero_llm_graphs(
    questions: Sequence[dict],
    agents: Sequence[dict],
) -> List[Any]:
    graphs = []
    for q in questions:
        reading = str(q.get("reading") or q.get("context") or "")
        pre = bp.fast_extract_entities_and_edges(reading)
        sample = {"id": q["qid"], "question": q["question"], "context": reading, "answer": ""}
        g_f = build_graph_qa(
            sample, None, None, agents, None,
            preextracted=pre, kg_mode="zero_llm", fix_kg_llm=False, bidirectional_rel=False, sem_qref=False,
        )
        pyg_f = to_hetero(g_f, embed_nodes(None, g_f, dim_hash=64, embed_mode="id_only"), include_struct_feat=False, add_bidirectional_rel=False)
        pyg_f.qid = q["qid"]
        graphs.append(pyg_f)
    return graphs


def _slice_bundle(bundle: Dict[str, Any], idx: np.ndarray) -> Dict[str, Any]:
    ix = idx.tolist()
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
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=str(REPO))
    ap.add_argument("--config", default=str(REPO / "results/large_model/two_axis/frozen_large4_config.json"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--tasks", default=",".join(TASKS))
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--confirm-single-shot-test", action="store_true")
    ap.add_argument("--smoke-val-only", action="store_true")
    args = ap.parse_args()

    if not args.smoke_val_only and not args.confirm_single_shot_test:
        raise SystemExit("REFUSED: pass --confirm-single-shot-test for Step 4B single-shot test, or --smoke-val-only for validation smoke test.")

    repo_root = Path(args.repo)
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    models = list(cfg["pool_b_lite"]["models"])
    prompts = list(cfg["pool_b_lite"]["prompts"])
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]

    # Filter PAPER_BACKBONES & STRATEGY_TEMPLATES to exact frozen 3x3 = 9 agents
    bb_specs = [b for b in bp.PAPER_BACKBONES if b["bb_id"].split("::")[-1] in set(models)]
    st_specs = [s for s in STRATEGY_TEMPLATES if s["sid"] in set(prompts)]
    agents_meta = expand_agents(bb_specs, st_specs)
    seeds = tuple(42 + i for i in range(args.seeds))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"formula_fixed B-Lite ({len(agents_meta)} agents) | device={device} | smoke_val_only={args.smoke_val_only} | seeds={seeds}")

    spec = dict(SPECS["formula_fixed"])
    if int(spec.get("batch", 1)) < args.batch:
        spec["batch"] = args.batch

    results: Dict[str, Any] = {
        "meta": {
            "spec": "formula_fixed",
            "models": models,
            "prompts": prompts,
            "n_agents": len(agents_meta),
            "seeds": list(seeds),
            "device": str(device),
            "smoke_val_only": bool(args.smoke_val_only),
        },
        "tasks": {},
    }
    per_q_arrays: Dict[str, np.ndarray] = {}

    for task in tasks:
        if args.smoke_val_only:
            full_v = load_task_bundle_split(task, repo_root=repo_root, split="validation", models=models, prompts=prompts, include_qwen9b=False, limit=args.limit)
            f0 = np.where(full_v["folds"] == 0)[0]
            frest = np.where(full_v["folds"] != 0)[0]
            if len(f0) == 0 or len(frest) == 0:
                cut = max(2, full_v["n"] // 2)
                frest, f0 = np.arange(0, cut), np.arange(cut, full_v["n"])
            b_tr = _slice_bundle(full_v, frest)
            b_te = _slice_bundle(full_v, f0)
        else:
            b_tr = load_task_bundle_split(task, repo_root=repo_root, split="validation", models=models, prompts=prompts, include_qwen9b=False, limit=args.limit)
            b_te = load_task_bundle_split(task, repo_root=repo_root, split="test", allow_test=True, models=models, prompts=prompts, include_qwen9b=False, limit=args.limit)

        log(f"[{task}] building Zero-LLM graphs: val={b_tr['n']} + eval={b_te['n']} ...")
        g_tr = _build_zero_llm_graphs(b_tr["questions"], agents_meta)
        g_te = _build_zero_llm_graphs(b_te["questions"], agents_meta)
        bank = GraphBank(g_tr + g_te, device)
        bank_aids = list(bank.agent_names)

        # Build AnswerTable: real val answers/golds for 0..n_tr-1; dummy empty for n_tr..n_tr+n_te-1 (NEVER read during fit!)
        n_tr, n_te = b_tr["n"], b_te["n"]
        ans_2d = [[b_tr["matrix"][aid][i] for aid in bank_aids] for i in range(n_tr)] + [[""] * len(bank_aids) for _ in range(n_te)]
        golds_all = list(b_tr["golds"]) + [""] * n_te
        table = AnswerTable(ans_2d, golds_all, device)

        unique_folds = sorted(set(b_tr["folds"].tolist()))
        fits: List[Tuple[int, Sequence[int], Sequence[int]]] = []
        for s in seeds:
            if len(unique_folds) >= 2:
                for fk in unique_folds:
                    tr_ids, va_ids, _ = split_fold(b_tr["folds"], b_tr["groups"], fk, seed=s)
                    if tr_ids and va_ids:
                        fits.append((s, tr_ids, va_ids))
            else:
                cut = max(1, int(0.8 * n_tr))
                fits.append((s, list(range(cut)), list(range(cut, n_tr)) or [0]))

        log(f"[{task}] fitting {len(fits)} formula_fixed routers strictly on validation ...")
        rg = RouterGroup(spec, bank, table, bank_aids, task, fits)
        rg.fit()

        te_indices = list(range(n_tr, n_tr + n_te))
        preds_list = rg.predict([te_indices] * len(fits))
        probs_mean = torch.stack(preds_list, dim=0).mean(dim=0).cpu().numpy()  # [n_te, 9]

        t_res: Dict[str, Any] = {"n_val": n_tr, "n_eval": n_te, "agent_names": bank_aids, "k_results": {}}
        for k in (len(bank_aids), 5, 3):
            f1_a, em_a = _vote_per_q(probs_mean, b_te["matrix"], bank_aids, b_te["golds"], k=k)
            t_res["k_results"][f"K={k}"] = summarize_scores(f1_a, em_a, b_te["is_yesno"], task)
            per_q_arrays[f"{task}__K{k}__f1"] = f1_a
            per_q_arrays[f"{task}__K{k}__em"] = em_a

        results["tasks"][task] = t_res
        write_json(results, out_dir / "test_formula_fixed_results.json")
        log(f"[{task}] K={len(bank_aids)} F1={t_res['k_results'][f'K={len(bank_aids)}']['f1']} EM={t_res['k_results'][f'K={len(bank_aids)}']['em']}")

    np.savez_compressed(out_dir / "test_formula_fixed_per_q.npz", **per_q_arrays)
    log("DONE Step 4B formula_fixed T4")


if __name__ == "__main__":
    main()
