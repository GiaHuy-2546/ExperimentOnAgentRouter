# -----------------------
import sys, os, yaml
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
# --------------------------------

import os, re, json, time, glob, argparse, math, random, asyncio
from typing import Dict, Any, List, Tuple, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from tqdm import tqdm

from collections import defaultdict, Counter

import threading

from torch_geometric.data import HeteroData

# Optional Together presence check (not required when using OpenAI-compatible/vLLM endpoint)
try:
    from together import Together as _Check  # noqa: F401
except ImportError:
    _Check = None

from agentrouter_train import OpenAILLM
from agentrouter_train import RouterGNN
from agentrouter_train import load_pyg, find_json_by_question, read_json, truncate, subgraph_blocks
from agentrouter_train import canon_for_match, exact_match, f1_score

from AgentTrainer import Trainer  


# -----------------------
# Helpers: KL to target, type supervision CE, specialization regularizers
# -----------------------
def kl_to_target_dist(logits: torch.Tensor, target_dist: torch.Tensor) -> torch.Tensor:
    """
    logits: [A]
    target_dist: [A] (sum=1)
    Return KL( target || softmax(logits) )
    """
    logp = F.log_softmax(logits, dim=-1)
    tgt = target_dist / (target_dist.sum() + 1e-9)
    return F.kl_div(logp, tgt, reduction="sum")


def task_supervised_ce(task_logits: torch.Tensor, qtype_id: Optional[int], label_smoothing: float = 0.05):
    """
    Supervise task_head with qtype_id when provided; otherwise return 0.
    """
    if qtype_id is None or qtype_id < 0:
        return task_logits.new_tensor(0.0)
    target = torch.tensor([int(qtype_id)], device=task_logits.device, dtype=torch.long)
    return F.cross_entropy(task_logits.unsqueeze(0), target, label_smoothing=label_smoothing)


def skill_regularizers(model: RouterGNN, l1: float = 2e-4, orth: float = 1e-4) -> torch.Tensor:
    """
    Regularize agent×type and backbone×type raw skill matrices:
      - L1 sparsity
      - Row-wise orthogonality (reduce correlation)
    """
    if not (hasattr(model, "_agent_task_skill_raw") and hasattr(model, "_bb_task_skill_raw")):
        return torch.tensor(0.0, device="cpu")

    S_agent_raw = model._agent_task_skill_raw
    S_bb_raw = model._bb_task_skill_raw
    device = S_agent_raw.device
    reg = torch.zeros((), device=device)

    # L1 sparsity
    reg = reg + l1 * (S_agent_raw.abs().sum() + S_bb_raw.abs().sum())

    # Row orthogonality penalty
    def _orth(mat: torch.Tensor) -> torch.Tensor:
        eps = 1e-6
        S = torch.relu(mat)
        S_norm = S / (S.norm(dim=1, keepdim=True) + eps)
        G = torch.matmul(S_norm, S_norm.t())
        I = torch.eye(G.size(0), device=G.device)
        return ((G - I) ** 2).mean()

    reg = reg + orth * (_orth(S_agent_raw) + _orth(S_bb_raw))
    return reg

# -----------------------
# CLI
# -----------------------
def parse_args():
    parser = argparse.ArgumentParser()

    # config
    parser.add_argument("--config", type=str, default="", help="YAML config file")

    # dataset paths
    parser.add_argument("--pt_path", type=str, default="data/2wiki_train_pyg.pt")
    parser.add_argument("--json_dir", type=str, default="data/2wiki_train_json")
    parser.add_argument("--out_dir", type=str, default="runs/2wiki")
    parser.add_argument("--epochs", type=int, default=20)

    # optional val/test
    parser.add_argument("--val_pt_path", type=str, default="data/2wiki_val_pyg.pt")
    parser.add_argument("--val_json_dir", type=str, default="data/2wiki_val_json")
    parser.add_argument("--test_pt_path", type=str, default="data/2wiki_test_pyg.pt")
    parser.add_argument("--test_json_dir", type=str, default="data/2wiki_test_json")

    # training hparams
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible training")
    parser.add_argument("--cache_path", type=str, default="", help="Optional shared agent_answers_cache.jsonl path")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--hid_dim", type=int, default=128)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--shuffle", action="store_true")
    parser.add_argument("--device", type=str, choices=["auto", "cpu", "cuda", "mps"], default="cpu")

    # LLM
    parser.add_argument("--use_llm", type=int, default=1)
    parser.add_argument("--llm_model", type=str, default="meta-llama/Llama-3.1-8B-Instruct")
    parser.add_argument("--llm_temp", type=float, default=0.9)
    parser.add_argument("--llm_max_tokens", type=int, default=3000)
    parser.add_argument("--llm_delay", type=float, default=0.3)
    parser.add_argument("--agents_cfg", type=str, default="prompts/roles.json")

    # concurrency
    parser.add_argument("--llm_workers_train", type=int, default=8)

    # target distribution
    parser.add_argument("--target_tau", type=float, default=0.25)
    parser.add_argument("--label_smooth", type=float, default=1e-3)

    # entropy regs
    parser.add_argument("--entropy_reg", type=float, default=0.001)
    parser.add_argument("--backbone_entropy", type=float, default=0.02,
                        help="Encourage high entropy over backbone masses to avoid routing collapse to a single backbone")
    parser.add_argument("--bb_role_entropy", type=float, default=0.1,
                        help="(reserved) Encourage high entropy among roles within the same backbone")

    # eval top-k
    parser.add_argument("--topk_eval", type=int, default=24,
                        help="Use top-k agents (by prob) to aggregate answers during validation/test (paper default: 24)")

    parser.add_argument(
                        "--dataset",
                        type=str,
                        choices=["hotpotqa", "2wiki", "newsqa", "triviaqa"],
                        default=None,
                        help="Select dataset to load type vocab from prompts/{dataset}.json; if None, use DEFAULT_TYPE_VOCAB.")
    # checkpoint
    parser.add_argument("--resume", type=str, default="",
                        help="Path to checkpoint to resume or evaluate")

    # eval control
    parser.add_argument("--eval_allow_llm", type=int, default=1)
    parser.add_argument("--eval_only", action="store_true",
                        help="Only load checkpoint and run evaluation (skip training)")
    parser.add_argument("--eval_split", type=str, choices=["val", "test", "both"], default="test",
                        help="Which split(s) to evaluate when --eval_only is set")

    # ===== type supervision / specialization / instance norm =====
    parser.add_argument("--lambda_type_ce", type=float, default=0.3,
                        help="weight for supervised CE on question type")
    parser.add_argument("--lambda_skill_l1", type=float, default=2e-4,
                        help="L1 sparsity on agent/backbone type-skill matrices")
    parser.add_argument("--lambda_skill_orth", type=float, default=1e-4,
                        help="row-orthogonality regularizer on type-skill matrices")
    parser.add_argument("--type_label_smoothing", type=float, default=0.05,
                        help="label smoothing for question-type CE")
    parser.add_argument("--use_instance_norm", type=int, default=1,
                        help="z-score logits per-example before softmax in RouterGNN")

    # ===== verbosity & debug =====
    parser.add_argument("--verbose", type=int, default=1,
                        help="1=print rich debug periodically; 0=silent")
    parser.add_argument("--debug_every", type=int, default=50,
                        help="print debug info every N training steps")
    parser.add_argument("--debug_every_eval", type=int, default=100,
                        help="print debug info every N eval samples")
    parser.add_argument("--log_p_task_topk", type=int, default=5,
                        help="top-k type probs to print from p_task")
    parser.add_argument("--log_agents_topk", type=int, default=5,
                        help="top-k agents to print by prob")

    args = parser.parse_args()

    # YAML config override (cmdline has priority)
    if args.config and os.path.exists(args.config):
        with open(args.config, "r", encoding="utf-8") as f:
            yaml_cfg = yaml.safe_load(f)
        for k, v in yaml_cfg.items():
            if hasattr(args, k) and getattr(args, k) == parser.get_default(k):
                setattr(args, k, v)

    return args


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def _torch_load_compat(path: str):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _load_ckpt_into_trainer(trainer: Trainer, ckpt_path: str):
    if not (ckpt_path and os.path.exists(ckpt_path)):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    ckpt = _torch_load_compat(ckpt_path)
    print(f"[eval_only] loading checkpoint from: {ckpt_path}")

    if "metadata" in ckpt:
        trainer.metadata = ckpt["metadata"]
        in_dim = int(trainer.graphs[0]["question"].x.size(-1))
        trainer.model = RouterGNN(
            in_dim=in_dim,
            hid_dim=trainer.args.hid_dim,
            num_layers=trainer.args.layers,
            metadata=trainer.metadata,
            bb_vocab=trainer.bb_vocab,
            role_vocab=trainer.role_vocab,
            type_label_smoothing=trainer.args.type_label_smoothing,
            use_instance_norm=bool(trainer.args.use_instance_norm),
            dataset_name=trainer.args.dataset,
        ).to(trainer.device)
        print("[eval_only] model rebuilt with ckpt metadata")
        if hasattr(trainer.model, "_type_vocab_list"):
            print(f"[TypeVocab] {len(trainer.model._type_vocab_list)} classes: {trainer.model._type_vocab_list}")

    state = ckpt["model"]
    if any(k.startswith("module.") for k in state.keys()):
        state = {k.replace("module.", ""): v for k, v in state.items()}
    missing, unexpected = trainer.model.load_state_dict(state, strict=False)
    print("[eval_only] load_state_dict -> missing:", missing, "unexpected:", unexpected)


def main():
    args = parse_args()
    set_seed(int(args.seed))
    print(f"[Seed] Fixed random seed = {args.seed}")
    os.makedirs(args.out_dir, exist_ok=True)

    # Build Trainer (loads train graphs)
    trainer = Trainer(args)

    # Directly read val/test datasets
    if not (args.val_pt_path and os.path.exists(args.val_pt_path)):
        raise FileNotFoundError(f"val_pt_path not found: {args.val_pt_path}")
    if not (args.test_pt_path and os.path.exists(args.test_pt_path)):
        raise FileNotFoundError(f"test_pt_path not found: {args.test_pt_path}")
    if not (args.val_json_dir and os.path.exists(args.val_json_dir)):
        raise FileNotFoundError(f"val_json_dir not found: {args.val_json_dir}")
    if not (args.test_json_dir and os.path.exists(args.test_json_dir)):
        raise FileNotFoundError(f"test_json_dir not found: {args.test_json_dir}")

    val_graphs  = load_pyg(args.val_pt_path)
    test_graphs = load_pyg(args.test_pt_path)

    print(f"[Datasets] train={len(trainer.graphs)} ({args.pt_path})")
    print(f"[Datasets]  val ={len(val_graphs)}  ({args.val_pt_path})")
    print(f"[Datasets]  test={len(test_graphs)} ({args.test_pt_path})")
    print(f"[JSON dirs] train={args.json_dir} | val={args.val_json_dir} | test={args.test_json_dir}")

    # ====================== EVAL ONLY ======================
    # -------- Eval-only: single-pass top-1..top-24 sweep + per-agent metrics --------
    if args.eval_only:
        if not (args.resume and os.path.exists(args.resume)):
            raise FileNotFoundError(f"[eval_only] checkpoint not found: {args.resume}")
        _load_ckpt_into_trainer(trainer, args.resume)

        topk_results_path = os.path.join(args.out_dir, "eval_only_topk1_24_results.jsonl")
        if os.path.exists(topk_results_path):
            os.remove(topk_results_path)

        print(f"[eval_only] Running single-pass top-k sweep (1..24) for split={args.eval_split}")
        ks = list(range(1, 25))
        allow_llm = bool(args.eval_allow_llm)
        t_eval0 = time.time()

        with open(topk_results_path, "a", encoding="utf-8") as f:
            if args.eval_split in ("val", "both"):
                val_recs, _ = trainer.evaluate_topk_sweep(
                    val_graphs, args.val_json_dir, ks=ks, split_name="val", allow_new_llm=allow_llm
                )
                for rec in val_recs:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    print(f"[eval_only][val] topk={rec['topk']} EM={rec['EM']:.4f} F1={rec['F1']:.4f}")

            if args.eval_split in ("test", "both"):
                test_recs, per_agent_metrics = trainer.evaluate_topk_sweep(
                    test_graphs, args.test_json_dir, ks=ks, split_name="test", allow_new_llm=allow_llm
                )
                for rec in test_recs:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    print(f"[eval_only][test] topk={rec['topk']} EM={rec['EM']:.4f} F1={rec['F1']:.4f}")

                rec_agents = {
                    "split": "test",
                    "topk": "per_agent",
                    "per_agent_metrics": per_agent_metrics,
                }
                f.write(json.dumps(rec_agents, ensure_ascii=False) + "\n")
                print(f"[eval_only][test] per-agent metrics written ({len(per_agent_metrics)} agents).")

        eval_pure_sec = time.time() - t_eval0
        tlog = os.environ.get("AGENTROUTER_TIMING_LOG", "").strip()
        if tlog:
            with open(tlog, "a", encoding="utf-8") as tf:
                tf.write(json.dumps({"stage": "phase3_eval_only", "pure_sec": round(eval_pure_sec, 3)}) + "\n")
        print(f"[eval_only] Sweep results written to: {topk_results_path} (pure={eval_pure_sec:.2f}s)")
        return

    # ====================== Train + Eval ======================
    ckpt_path = os.path.join(args.out_dir, "router.ckpt.pt")
    ckpt = None
    start_ep = 1
    best_val_f1 = -1.0
    best_val_epoch = 0
    best_val_em = -1.0  # 仅用于展示

    if getattr(args, "resume", "") and os.path.exists(args.resume):
        ckpt = _torch_load_compat(args.resume)
        print(f"[resume] loading checkpoint from: {args.resume}")

        if "metadata" in ckpt:
            trainer.metadata = ckpt["metadata"]
            in_dim = int(trainer.graphs[0]["question"].x.size(-1))
            trainer.model = RouterGNN(
                in_dim=in_dim,
                hid_dim=args.hid_dim,
                num_layers=args.layers,
                metadata=trainer.metadata,
                bb_vocab=trainer.bb_vocab,
                role_vocab=trainer.role_vocab,
                type_label_smoothing=args.type_label_smoothing,
                use_instance_norm=bool(args.use_instance_norm),
                dataset_name=args.dataset,
            ).to(trainer.device)
            print("[resume] model rebuilt with ckpt metadata")
            if hasattr(trainer.model, "_type_vocab_list"):
                print(f"[TypeVocab] {len(trainer.model._type_vocab_list)} classes: {trainer.model._type_vocab_list}")

        state = ckpt["model"]
        if any(k.startswith("module.") for k in state.keys()):
            state = {k.replace("module.", ""): v for k, v in state.items()}
        missing, unexpected = trainer.model.load_state_dict(state, strict=False)
        print("[resume] load_state_dict -> missing:", missing, "unexpected:", unexpected)

        if "opt" in ckpt:
            try:
                trainer.opt.load_state_dict(ckpt["opt"])
                print("[resume] optimizer state restored")
            except Exception as e:
                print("[resume] optimizer restore failed:", repr(e))

        start_ep = int(ckpt.get("epoch", 0)) + 1
        best_val_f1 = float(ckpt.get("metrics", {}).get("val_F1", -1.0))
        best_val_em = float(ckpt.get("metrics", {}).get("val_EM", -1.0))
        best_val_epoch = int(ckpt.get("epoch", 0)) if best_val_f1 >= 0 else 0
        print(f"[resume] start_ep={start_ep}, best_val_f1={best_val_f1:.3f} (epoch {best_val_epoch})")

    # Train loop
    t_train0 = time.time()
    for ep in range(start_ep, args.epochs + 1):
        print(f"\n========== Epoch {ep} ==========")
        avg_loss, avg_em, avg_f1 = trainer.train(trainer.graphs, args.json_dir)
        print(f"[Epoch {ep}] Train: loss={avg_loss:.4f} EM={avg_em:.3f} F1={avg_f1:.3f}")

        val_em, val_f1 = trainer.evaluate(
            val_graphs, args.val_json_dir, split_name="val",
            allow_new_llm=bool(args.eval_allow_llm)
        )
        print(f"[Epoch {ep}] Val:   EM={val_em:.3f} F1={val_f1:.3f}")

        test_em, test_f1 = trainer.evaluate(
            test_graphs, args.test_json_dir, split_name="test",
            allow_new_llm=bool(args.eval_allow_llm)
        )
        print(f"[Epoch {ep}] Test:  EM={test_em:.3f} F1={test_f1:.3f}")

        # 仅按 validation F1 保存；严格提升才覆盖；相等时保留更早期 ckpt
        if val_f1 > best_val_f1 + 1e-12:
            torch.save({
                "model": trainer.model.state_dict(),
                "opt": trainer.opt.state_dict(),
                "args": vars(args),
                "epoch": ep,
                "metadata": trainer.metadata,
                "metrics": {
                    "train_loss": avg_loss,
                    "train_EM": avg_em,
                    "train_F1": avg_f1,
                    "val_EM": val_em,
                    "val_F1": val_f1,
                    "test_EM": test_em,
                    "test_F1": test_f1
                }
            }, ckpt_path)
            best_val_f1 = val_f1
            best_val_em = val_em
            best_val_epoch = ep
            print(f"[OK] new best on val -> F1={best_val_f1:.3f} (epoch {best_val_epoch}); saved {ckpt_path}")
        elif abs(val_f1 - best_val_f1) <= 1e-12:
            # 并列时不覆盖，保留更早期 ckpt
            print(f"[TIE] val F1 ties best ({best_val_f1:.3f}); keep earlier ckpt from epoch {best_val_epoch}.")
        else:
            print(f"[SKIP] no val improvement over best F1={best_val_f1:.3f} (epoch {best_val_epoch}).")

        # epoch log
        metrics_path = os.path.join(args.out_dir, "epoch_train_log.jsonl")
        rec = {
            "epoch": ep,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
            "train_loss": avg_loss,
            "train_EM": avg_em,
            "train_F1": avg_f1,
            "val_EM": val_em,
            "val_F1": val_f1,
            "test_EM": test_em,
            "test_F1": test_f1,
            "topk_eval": args.topk_eval
        }
        with open(metrics_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"[DONE] Training finished. Best VAL F1={best_val_f1:.4f} (EM={best_val_em:.4f}) @ epoch {best_val_epoch}.")
    if os.path.exists(ckpt_path):
        _load_ckpt_into_trainer(trainer, ckpt_path)
    final_test_em, final_test_f1 = trainer.evaluate(
        test_graphs, args.test_json_dir, split_name="test",
        allow_new_llm=bool(args.eval_allow_llm)
    )
    train_pure_sec = time.time() - t_train0
    tlog = os.environ.get("AGENTROUTER_TIMING_LOG", "").strip()
    if tlog:
        with open(tlog, "a", encoding="utf-8") as tf:
            tf.write(json.dumps({"stage": "phase3_train", "pure_sec": round(train_pure_sec, 3)}) + "\n")
    print(f"[FINAL TEST (best-val ckpt @ ep {best_val_epoch})] EM={final_test_em:.4f} F1={final_test_f1:.4f} (pure_train={train_pure_sec:.2f}s)")



if __name__ == "__main__":
    main()
