# -*- coding: utf-8 -*-
"""
Rows 5 and 6 of the paper's table (Kaggle T4, no LLM calls): the router without and with the KG, on the same 9 answers.

Part "test": both routers are trained on validation (3 seeds x 5 folds) and scored once on test.
  row 6 `kg`:    `formula_fixed`, the same router as `run_test_formula_fixed_t4.py`.
  row 5 `no_kg`: the same router and training, with every edge from or to an entity node removed. The question node holds
                 no question text, so this router must give every question the same weights. The script checks that.
Part "validation": the released router with 24 agents and 24 graph-building calls against rows 5 and 6 (9 agents, no such
  calls), out of fold. It supports using row 6 to stand for the paper on test.

    python upgrades/large4/run_rows_5_6_t4.py --out <dir> --confirm-single-shot-test
    python upgrades/large4/run_rows_5_6_t4.py --out <dir> --smoke-val-only --limit 20 --seeds 1
"""
from __future__ import annotations

import pyarrow  # noqa: F401  (import before torch)

import argparse
import gc
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import HeteroData

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
for _p in (str(REPO / "upgrades"), str(REPO / "improved"), str(REPO / "improved" / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from large4.run_test_formula_fixed_t4 import _build_zero_llm_graphs, _slice_bundle, bp, log  # noqa: E402
from agentrouter_train.fast_router import AnswerTable, GraphBank, RouterGroup, SPECS, split_fold  # noqa: E402
from agentrouter_train.routing_utils import INVALID_VOTE_ANSWERS  # noqa: E402
from agentrouter_train.text_utils import canon_for_match, exact_match, f1_score  # noqa: E402
from graph_build.agents import ReplayLinkConnector, STRATEGY_TEMPLATES, expand_agents  # noqa: E402
from graph_build.builders import build_graph_qa  # noqa: E402
from graph_build.pyg_utils import embed_nodes, to_hetero  # noqa: E402
from large4.common import TASKS, boot_ci, detect_yesno, fmt_ci, load_task_bundle_split, pct, write_json  # noqa: E402


def drop_kg(graphs: Sequence[HeteroData]) -> List[HeteroData]:
    """Only the question node, the agent nodes and the edges between them. One unconnected zero node keeps the shapes valid."""
    out = []
    for g in graphs:
        h = HeteroData()
        h["question"].x, h["agent"].x = g["question"].x, g["agent"].x
        h["entity"].x = torch.zeros((1, g["question"].x.size(-1)))
        for et in g.edge_types:
            if "entity" not in (et[0], et[2]):
                h[et].edge_index = g[et].edge_index
        h.agent_names = g.agent_names
        out.append(h)
    return out


def vote(probs: np.ndarray, answers: Dict[str, List[str]], agents: Sequence[str], golds: Sequence[str]) -> Tuple[List[str], np.ndarray, np.ndarray]:
    """Weighted vote of all agents, as in the test run of row 6. Returns the chosen answers, F1 and EM."""
    picks = []
    for i in range(len(golds)):
        buckets: Dict[str, float] = defaultdict(float)
        texts: Dict[str, Counter] = defaultdict(Counter)
        for j in sorted(range(len(agents)), key=lambda j: (-float(probs[i, j]), j)):
            ans = str(answers[agents[j]][i] or "").strip()
            key = canon_for_match(ans)
            if not key or key in INVALID_VOTE_ANSWERS:
                continue
            buckets[key] += max(float(probs[i, j]), 1e-9)
            texts[key][ans] += 1
        picks.append(texts[max(buckets, key=buckets.get)].most_common(1)[0][0] if buckets else "")
    return picks, np.array([f1_score(p, g) for p, g in zip(picks, golds)]), np.array([float(exact_match(p, g)) for p, g in zip(picks, golds)])


def slices(task: str, yn: np.ndarray) -> Dict[str, np.ndarray]:
    out = {"all": np.ones(len(yn), bool)}
    if task == "vimqa":
        out.update(yes_no=yn, not_yes_no=~yn)
    return {k: m for k, m in out.items() if m.any()}


def compare(task: str, f1: Dict[str, np.ndarray], pairs, yn: np.ndarray, groups: Sequence[str]) -> Dict[str, Any]:
    g = np.array(groups)
    return {s: {"n": int(m.sum()), "f1": {k: pct(v[m]) for k, v in f1.items()},
                "diff_95ci": {f"{a} - {b}": boot_ci((f1[a] - f1[b])[m], g[m]) for a, b in pairs}} for s, m in slices(task, yn).items()}


def gpu_gb() -> float:
    if not torch.cuda.is_available():
        return 0.0
    gb = torch.cuda.max_memory_allocated() / 2 ** 30
    torch.cuda.reset_peak_memory_stats()
    return round(gb, 2)


def spread(probs: np.ndarray) -> float:
    """Largest difference in one agent's weight between two questions."""
    return float((probs.max(0) - probs.min(0)).max())


def part_test(task, args, cfg, seeds, device, rows) -> Dict[str, Any]:
    models, prompts = list(cfg["pool_b_lite"]["models"]), list(cfg["pool_b_lite"]["prompts"])
    load = lambda **kw: load_task_bundle_split(task, repo_root=REPO, models=models, prompts=prompts, include_qwen9b=False, limit=args.limit, **kw)
    if args.smoke_val_only:
        full = load(split="validation")
        cut = max(2, int(0.7 * full["n"]))
        b_tr, b_te = _slice_bundle(full, np.arange(cut)), _slice_bundle(full, np.arange(cut, full["n"]))
    else:
        b_tr, b_te = load(split="validation"), load(split="test", allow_test=True)
    meta = expand_agents([b for b in bp.PAPER_BACKBONES if b["bb_id"].split("::")[-1] in models], [s for s in STRATEGY_TEMPLATES if s["sid"] in prompts])
    log(f"[{task}] graphs: validation {b_tr['n']} + eval {b_te['n']}")
    graphs = _build_zero_llm_graphs(b_tr["questions"], meta) + _build_zero_llm_graphs(b_te["questions"], meta)
    n_tr, n_te = b_tr["n"], b_te["n"]
    fits = []
    for s in seeds:
        for k in sorted(set(b_tr["folds"].tolist())):
            tr, va, _ = split_fold(b_tr["folds"], b_tr["groups"], k, seed=s)
            if tr and va:
                fits.append((s, tr, va))
    f1, em, weights, picks, res = {}, {}, {}, {}, {}
    for name in ("kg", "no_kg"):
        bank = GraphBank(graphs if name == "kg" else drop_kg(graphs), device)
        agents = list(bank.agent_names)
        # Test golds and answers are left empty here, so training cannot see them.
        table = AnswerTable([[b_tr["matrix"][a][i] for a in agents] for i in range(n_tr)] + [[""] * len(agents)] * n_te, list(b_tr["golds"]) + [""] * n_te, device)
        spec = dict(SPECS["formula_fixed"], batch=16)
        grp = RouterGroup(spec, bank, table, agents, task, fits)
        grp.fit()
        each = torch.stack(grp.predict([list(range(n_tr, n_tr + n_te))] * len(fits))).cpu().numpy()
        if name == "no_kg":
            widest = max(spread(p) for p in each)
            log(f"[{task}] no_kg: largest change of a weight between two questions = {widest:.1e}")
            if widest > 1e-3:
                raise SystemExit("The router without KG still tells questions apart. Something of the graph is left in it.")
        weights[name] = each.mean(0)
        picks[name], f1[name], em[name] = vote(weights[name], b_te["matrix"], agents, b_te["golds"])
        res[f"gpu_gb_{name}"] = gpu_gb()
        log(f"[{task}] {name}: F1 {pct(f1[name])} EM {pct(em[name])} | GPU {res[f'gpu_gb_{name}']} GB")
        del grp, bank, table
        gc.collect()
        torch.cuda.empty_cache()
    single = agents[int(np.argmax([np.mean([f1_score(b_tr["matrix"][a][i], b_tr["golds"][i]) for i in range(n_tr)]) for a in agents]))]
    f1["single"] = np.array([f1_score(a, g) for a, g in zip(b_te["matrix"][single], b_te["golds"])])
    res.update(single_agent=single, em={k: pct(v) for k, v in em.items()}, fixed_weights={a: round(float(w), 4) for a, w in zip(agents, weights["no_kg"][0])},
               kg_weight_spread=round(spread(weights["kg"]), 4), results=compare(task, f1, [("kg", "no_kg"), ("kg", "single"), ("no_kg", "single")], b_te["is_yesno"], b_te["groups"]))
    for i, qid in enumerate(b_te["qids"]):
        rows.append({"task": task, "qid": qid, "group": b_te["groups"][i], "is_yesno": bool(b_te["is_yesno"][i]), **{f"{k}_f1": float(v[i]) for k, v in f1.items()},
                     "kg_answer": picks["kg"][i], "no_kg_answer": picks["no_kg"][i], "agents": agents, "kg_weights": weights["kg"][i].tolist(), "no_kg_weights": weights["no_kg"][i].tolist()})
    return res


def part_validation(task, args, cfg, seeds, device, rows) -> Dict[str, Any]:
    models, prompts = list(cfg["pool_b_lite"]["models"]), list(cfg["pool_b_lite"]["prompts"])
    bp.REPO, bp.BACKBONE_ORDER, bp.ACTIVE_BACKBONES = REPO, bp.PAPER_BACKBONE_ORDER, list(bp.PAPER_BACKBONES)
    bp.ACTIVE_ANS_ROOT = REPO / "data" / "llm_answers" / "paper_models" / "validation"
    td = bp.load_task_data(task)
    if args.limit:
        n = args.limit
        td.update(df=td["df"].iloc[:n].reset_index(drop=True), answers_24={k: v[:n] for k, v in td["answers_24"].items()}, **{k: td[k][:n] for k in ("qids", "golds", "groups", "folds")})
        td["folds"] = np.arange(n) % 5
    nine = [a for a in td["agent_ids_24"] if a.split("::")[1] in models and a.split("::")[3] in prompts]
    td9 = dict(td, agent_ids_24=nine)
    all24, meta9 = expand_agents(bp.PAPER_BACKBONES, STRATEGY_TEMPLATES), expand_agents([b for b in bp.PAPER_BACKBONES if b["bb_id"].split("::")[-1] in models], [s for s in STRATEGY_TEMPLATES if s["sid"] in prompts])
    released, questions = [], []
    for row in td["df"].itertuples(index=False):
        reading = str(row.reading or row.context or "")
        questions.append({"qid": str(row.qid), "question": str(row.question), "context": str(row.context), "reading": reading})
        sample = {"id": str(row.qid), "question": str(row.question), "context": reading, "answer": ""}
        g = build_graph_qa(sample, None, None, all24, ReplayLinkConnector(td["links_by_qid"].get(str(row.qid), {})), preextracted=bp.fast_extract_entities_and_edges(reading),
                           kg_mode="llm", fix_kg_llm=False, bidirectional_rel=False, sem_qref=False)
        released.append(to_hetero(g, embed_nodes(None, g, dim_hash=64, embed_mode="id_only"), include_struct_feat=False, add_bidirectional_rel=False))
    small = _build_zero_llm_graphs(questions, meta9)
    f1, res = {}, {}
    for name, spec, graphs, data, batch in (("released_24", "original", released, td, 8), ("kg_9", "formula_fixed", small, td9, 16), ("no_kg_9", "formula_fixed", drop_kg(small), td9, 16)):
        bp.ACTIVE_BATCH = batch
        probs, grp = bp.run_cv_router(spec, GraphBank(graphs, device), data, device, seeds=seeds)
        runs = [vote(p, data["answers_24"], data["agent_ids_24"], td["golds"]) for p in probs]
        f1[name] = np.mean([r[1] for r in runs], axis=0)
        res[f"gpu_gb_{name}"] = gpu_gb()
        log(f"[{task}] validation {name}: F1 {pct(f1[name])} | GPU {res[f'gpu_gb_{name}']} GB")
        del grp
        gc.collect()
        torch.cuda.empty_cache()
    yn = np.array([detect_yesno(q["question"], task) for q in questions])
    res["results"] = compare(task, f1, [("kg_9", "released_24"), ("kg_9", "no_kg_9")], yn, td["groups"])
    rows += [{"task": task, "qid": td["qids"][i], "group": td["groups"][i], "is_yesno": bool(yn[i]), **{f"{k}_f1": float(v[i]) for k, v in f1.items()}} for i in range(len(yn))]
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tasks", default=",".join(TASKS))
    ap.add_argument("--parts", default="test,validation")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--confirm-single-shot-test", action="store_true")
    ap.add_argument("--smoke-val-only", action="store_true", help="Never touches test: the last 30%% of validation plays its role")
    args = ap.parse_args()
    if not (args.smoke_val_only or args.confirm_single_shot_test):
        raise SystemExit("Pass --confirm-single-shot-test, or --smoke-val-only for a small test.")
    cfg = json.loads((REPO / "results/large_model/two_axis/frozen_large4_config.json").read_text(encoding="utf-8"))
    out, device, seeds = Path(args.out), torch.device("cuda" if torch.cuda.is_available() else "cpu"), tuple(42 + i for i in range(args.seeds))
    out.mkdir(parents=True, exist_ok=True)
    if device.type == "cpu" and not args.smoke_val_only:
        raise SystemExit("No GPU. In Kaggle: Settings > Accelerator > GPU T4 x2.")
    results: Dict[str, Any] = {"meta": {"device": str(device), "seeds": list(seeds), "smoke": args.smoke_val_only}, "test": {}, "validation": {}}
    for part, run in (("test", part_test), ("validation", part_validation)):
        if part not in args.parts.split(","):
            continue
        rows: List[Dict[str, Any]] = []
        for task in args.tasks.split(","):
            results[part][task] = run(task, args, cfg, seeds, device, rows)
            write_json(results, out / "rows_5_6_results.json")
            pd.DataFrame(rows).to_parquet(out / f"rows_5_6_{part}_per_question.parquet", index=False)
            report(results, out / "rows_5_6_report.md")
    log("DONE rows 5 and 6")


def report(results: Dict[str, Any], path: Path) -> None:
    lines = ["# Rows 5 and 6: router without and with the KG", ""]
    for part in ("test", "validation"):
        if not results[part]:
            continue
        names = list(next(iter(results[part].values()))["results"]["all"]["f1"])
        diffs = list(next(iter(results[part].values()))["results"]["all"]["diff_95ci"])
        lines += [f"## {part}", "", "| " + " | ".join(["Dataset", "Questions", "n"] + names + diffs) + " |", "|" + ":--|" * (3 + len(names) + len(diffs))]
        for t, r in results[part].items():
            for s, v in r["results"].items():
                lines.append("| " + " | ".join([t, s, str(v["n"])] + [f"{v['f1'][k]:.2f}" for k in names] + [fmt_ci(v["diff_95ci"][k]) for k in diffs]) + " |")
        lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
