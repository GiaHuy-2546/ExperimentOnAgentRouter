# -*- coding: utf-8 -*-
"""
Train, evaluate, verify, and save RouterGNN checkpoints for all 4 combinations:
  - router_models/small_model/original/{hotpotqa,newsqa,vimqa,viquad}.pt
  - router_models/small_model/improved/{hotpotqa,newsqa,vimqa,viquad}.pt
  - router_models/large_model/original/{hotpotqa,newsqa,vimqa,viquad}.pt
  - router_models/large_model/improved/{hotpotqa,newsqa,vimqa,viquad}.pt

Each checkpoint is trained on the passage-disjoint fold-0 split (seed=42, 70% train / 10% val early-stop / 20% held-out test),
stored in FP16 for compact repository size (~7-8 MB per file), and includes complete `model_kwargs`, `agent_names`,
training curve, and verified held-out test F1/EM metrics at K in {1, 3, 5, 10, 24}.

Also writes `router_models/metadata.json` summarizing all 16 trained networks.
"""

from __future__ import annotations

# Windows safety: import pyarrow BEFORE torch / torch_geometric
import pyarrow  # noqa: F401

import json
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

REPO = Path(__file__).resolve().parent.parent.parent
IMP = REPO / "improved"
sys.path.insert(0, str(IMP))
sys.path.insert(0, str(IMP / "scripts"))

import benchmark_paper_vs_improved as bm  # noqa: E402
from agentrouter_train.fast_router import AnswerTable, RouterGroup, SPECS, split_fold  # noqa: E402
from agentrouter_train.model import RouterGNN, build_router_model  # noqa: E402
from agentrouter_train.routing_utils import parse_backbone_role  # noqa: E402

TASKS = ("hotpotqa", "newsqa", "vimqa", "viquad")
SEED = 42
FOLD = 0
VAL_SHARE = 0.125
BATCH = 8
OUT_ROOT = REPO / "router_models"


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def eval_probs_at_ks(
    probs: np.ndarray,
    answers_24: Dict[str, List[str]],
    agent_ids: List[str],
    golds: List[str],
    test_idx: List[int],
    ks=(1, 3, 5, 10, 24),
) -> Dict[str, Dict[str, float]]:
    sub_ans = {a: [answers_24[a][i] for i in test_idx] for a in agent_ids}
    sub_g = [golds[i] for i in test_idx]
    out: Dict[str, Dict[str, float]] = {}
    for k in ks:
        f1, em = bm.weighted_vote_eval(probs, sub_ans, agent_ids, sub_g, k=k)
        out[f"K={k}"] = {"f1": round(float(f1), 2), "em": round(float(em), 2)}
    return out


def train_and_save_one(
    profile: str,
    mode: str,
    spec_name: str,
    task: str,
    bank,
    td: Dict[str, Any],
    device: torch.device,
) -> Dict[str, Any]:
    t0 = time.time()
    out_dir = OUT_ROOT / profile / mode
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{task}.pt"

    bank_aids = list(bank.agent_names)
    N = len(td["golds"])
    answers_2d = [[td["answers_24"][aid][i] for aid in bank_aids] for i in range(N)]
    table = AnswerTable(answers_2d, td["golds"], device)

    tr, va, te = split_fold(td["folds"], td["groups"], FOLD, val_share=VAL_SHARE, seed=SEED)
    spec = dict(SPECS[spec_name])
    spec["batch"] = BATCH

    # Build exact kwargs needed to reconstruct this network standalone later
    bbs = sorted({RouterGNN._norm(parse_backbone_role(a)[0]) for a in bank_aids})
    roles = sorted({RouterGNN._norm(parse_backbone_role(a)[1]) for a in bank_aids})
    cfg = dict(spec["model"])
    use_struct = bool(cfg.pop("struct", False))
    struct_dim = int(bank.struct.size(-1)) if (use_struct and bank.struct is not None) else 0
    model_kwargs = dict(
        arch=str(spec["arch"]),
        in_dim=int(bank.in_dim),
        hid_dim=256,
        dropout=0.2,
        num_layers=2,
        dataset_name=task,
        metadata=(list(bank.metadata[0]), [list(et) for et in bank.metadata[1]]),
        num_backbones=len(bbs),
        num_roles=len(roles),
        bb_vocab=bbs,
        role_vocab=roles,
        struct_feat_dim=struct_dim,
        **cfg,
    )

    set_all_seeds(SEED)
    grp = RouterGroup(spec, bank, table, bank_aids, task, [(SEED, tr, va)])
    fit_info = grp.fit()[0]

    # Predictions on held-out fold-0 test set (from RouterGroup)
    p_raw = grp.predict([te])[0].detach().cpu().numpy()
    target_aids = td["agent_ids_24"]
    perm = [bank_aids.index(a) for a in target_aids]
    p_aligned = p_raw[:, perm]
    test_metrics = eval_probs_at_ks(p_aligned, td["answers_24"], target_aids, td["golds"], te)

    # Extract released nn.Module state_dict and store in FP16
    net = grp.released(0)
    n_params = sum(p.numel() for p in net.parameters())
    sd_fp16 = {
        k: (v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu())
        for k, v in net.state_dict().items()
    }

    # Verify round-trip reload of FP16 checkpoint into fresh standalone model
    fresh_kw = dict(model_kwargs)
    fresh_arch = fresh_kw.pop("arch")
    fresh_kw["metadata"] = (list(fresh_kw["metadata"][0]), [tuple(et) for et in fresh_kw["metadata"][1]])
    reloaded = build_router_model(fresh_arch, **fresh_kw).to(device).eval()
    reloaded.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in sd_fp16.items()})

    max_diff = 0.0
    check_ids = te[: min(8, len(te))]
    with torch.no_grad():
        for i, gi in enumerate(check_ids):
            g = bank.graphs[gi].clone()
            for et in [et for et in g.edge_types if not g[et].edge_index.numel()]:
                del g[et]
            p_re = torch.softmax(reloaded(g.to(device))["logits"], dim=-1).cpu().numpy()
            max_diff = max(max_diff, float(np.abs(p_re - p_raw[i]).max()))

    payload = {
        "state_dict": sd_fp16,
        "dtype_stored": "float16",
        "profile": profile,
        "mode": mode,
        "task": task,
        "spec_name": spec_name,
        "train_config": {
            "lr": float(spec["lr"]),
            "epochs": int(spec["epochs"]),
            "batch": int(spec["batch"]),
            "tau": float(spec["tau"]),
            "cosine": bool(spec["cosine"]),
            "kl": str(spec["kl"]),
            "task_kl": float(spec["task_kl"]),
            "disagreement": bool(spec["disagreement"]),
            "val_metric": str(spec["val_metric"]),
            "type_ce": float(spec.get("type_ce", 0.0)),
            "bb_entropy": float(spec.get("bb_entropy", 0.0)),
            "cost": float(spec.get("cost", 0.0)),
        },
        "model_kwargs": model_kwargs,
        "agent_names": bank_aids,
        "seed": SEED,
        "fold": FOLD,
        "val_share": VAL_SHARE,
        "n_train": len(tr),
        "n_val": len(va),
        "n_test": len(te),
        "num_params": int(n_params),
        "best_epoch": int(fit_info["best_epoch"]),
        "best_val_score": float(fit_info["best_val"]),
        "val_curve": fit_info["curve"],
        "test_metrics": test_metrics,
        "fp16_max_prob_diff": round(max_diff, 6),
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    torch.save(payload, out_path)
    size_mb = out_path.stat().st_size / (1024 ** 2)
    elapsed = time.time() - t0
    print(
        f"  [SAVED] {profile}/{mode}/{task}.pt | {size_mb:.2f} MB | params={n_params:,} "
        f"| ep={fit_info['best_epoch']}/{spec['epochs']} | K24 F1={test_metrics['K=24']['f1']:.2f} "
        f"| K5 F1={test_metrics['K=5']['f1']:.2f} | fp16_diff={max_diff:.5f} | {elapsed:.1f}s",
        flush=True,
    )
    return {
        "path": str(out_path.relative_to(REPO)).replace("\\", "/"),
        "profile": profile,
        "mode": mode,
        "task": task,
        "size_mb": round(size_mb, 2),
        "num_params": int(n_params),
        "n_train": len(tr),
        "n_val": len(va),
        "n_test": len(te),
        "best_epoch": int(fit_info["best_epoch"]),
        "total_epochs": int(spec["epochs"]),
        "best_val_score": round(float(fit_info["best_val"]), 4),
        "val_metric": str(spec["val_metric"]),
        "test_metrics": test_metrics,
        "fp16_max_prob_diff": round(max_diff, 6),
        "train_seconds": round(elapsed, 1),
    }


def main() -> None:
    t_all = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Device] {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})", flush=True)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    profiles = [
        ("small_model", ("qwen2p5_3b", "llama3p2_3b", "gemma2_2b", "phi3p5_mini"), list(bm.BACKBONES), REPO / "data" / "llm_answers" / "validation"),
        ("large_model", ("qwen2p5_7b", "llama3_8b", "mixtral_8x7b", "gpt_oss_20b"), list(bm.PAPER_BACKBONES), REPO / "data" / "llm_answers" / "paper_models" / "validation"),
    ]

    summary: List[Dict[str, Any]] = []
    for profile_name, bb_order, bb_list, ans_root in profiles:
        print(f"\n================ PROFILE: {profile_name} ================", flush=True)
        bm.BACKBONE_ORDER = bb_order
        bm.ACTIVE_BACKBONES = bb_list
        bm.ACTIVE_ANS_ROOT = ans_root
        bm.ACTIVE_BATCH = BATCH

        for task in TASKS:
            print(f"\n[Load & Build Graphs] {profile_name} | {task} ...", flush=True)
            td = bm.load_task_data(task)
            bank_orig, bank_upg = bm.build_banks_for_task(td, device)
            summary.append(train_and_save_one(profile_name, "original", "original", task, bank_orig, td, device))
            summary.append(train_and_save_one(profile_name, "improved", "upgraded", task, bank_upg, td, device))
            del bank_orig, bank_upg
            if device.type == "cuda":
                torch.cuda.empty_cache()

    meta = {
        "description": "Trained RouterGNN checkpoints (FP16) for all 4 combinations: {small_model, large_model} x {original, improved}.",
        "split_protocol": f"Passage-disjoint fold {FOLD} of 5-fold CV (seed={SEED}, val_share={VAL_SHARE} of non-test split).",
        "dtype_stored": "float16",
        "total_models": len(summary),
        "total_size_mb": round(sum(r["size_mb"] for r in summary), 2),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_seconds": round(time.time() - t_all, 1),
        "models": summary,
    }
    (OUT_ROOT / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved {len(summary)} checkpoints ({meta['total_size_mb']:.2f} MB) in {meta['total_seconds']:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
