# -----------------------
import sys, os, yaml
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
# --------------------------------

import argparse, json, random, time
from typing import Dict, Any, List, Optional

import numpy as np
import torch

from agentrouter_train import build_router_model
from AgentTrainer import Trainer, load_pyg_multi


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="", help="YAML config file")

    # dataset paths (supports comma-separated multi-dataset paths for Joint EN / Bilingual H7)
    parser.add_argument("--pt_path", type=str, default="data/2wiki_train_pyg.pt")
    parser.add_argument("--json_dir", type=str, default="data/2wiki_train_json")
    parser.add_argument("--out_dir", type=str, default="runs/2wiki")
    parser.add_argument("--epochs", type=int, default=20)

    parser.add_argument("--val_pt_path", type=str, default="data/2wiki_val_pyg.pt")
    parser.add_argument("--val_json_dir", type=str, default="data/2wiki_val_json")
    parser.add_argument("--test_pt_path", type=str, default="data/2wiki_test_pyg.pt")
    parser.add_argument("--test_json_dir", type=str, default="data/2wiki_test_json")

    # training hparams
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cache_path", type=str, default="", help="Shared agent_answers_cache.jsonl (comma-separated ok)")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.2)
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
    parser.add_argument("--lang", type=str, choices=["en", "vi"], default="en")
    parser.add_argument("--llm_workers_train", type=int, default=8)

    # target distribution
    parser.add_argument("--target_tau", type=float, default=0.25)
    parser.add_argument("--label_smooth", type=float, default=1e-3)

    # Phase 2 architecture & optimization flags (all default to exact Baseline behavior!)
    parser.add_argument("--arch", type=str, choices=["router_gnn", "query_mlp", "bipartite_gnn"], default="router_gnn")
    parser.add_argument("--use_struct_feat", type=int, default=0, help="1=fuse entity structural metadata (H1)")
    parser.add_argument("--factorized", type=int, default=0, help="1=Factorized Backbone x Strategy scoring (H2)")
    parser.add_argument("--online_type", type=int, default=0, help="1=Online Question-Type Auxiliary Head (H2)")
    parser.add_argument("--learnable_temp", type=int, default=0, help="1=Learnable logit scale replacing z-norm (H2)")
    parser.add_argument("--use_residual", type=int, default=0, help="1=Residual + LayerNorm around HGTConv (H2)")

    parser.add_argument("--kl_reduction", type=str, choices=["batchmean", "sum"], default="batchmean",
                        help="'batchmean'=Baseline (divides by 24); 'sum'=exact KL (H2)")
    parser.add_argument("--disagreement_weight", type=int, default=0,
                        help="1=weight KL by per-question F1 spread & skip zero-variance samples (H2)")
    parser.add_argument("--grad_accum", type=int, default=1, help="Gradient accumulation steps (H2: 8)")
    parser.add_argument("--cosine_lr", type=int, default=0, help="1=CosineAnnealingLR schedule (H2)")
    parser.add_argument("--val_metric", type=str, choices=["vote_f1", "expected_f1"], default="vote_f1",
                        help="Checkpoint selection metric: 'vote_f1' (Baseline) or smooth 'expected_f1' (H2)")

    # Regularizers & cost-aware routing (Pillar 3)
    parser.add_argument("--entropy_reg", type=float, default=0.0)
    parser.add_argument("--backbone_entropy", type=float, default=0.0,
                        help="Weight encouraging cross-backbone probability diversity (e.g. 0.05)")
    parser.add_argument("--bb_role_entropy", type=float, default=0.0)
    parser.add_argument("--lambda_type_ce", type=float, default=0.0,
                        help="Weight for online question-type CE supervision (e.g. 0.25)")
    parser.add_argument("--lambda_cost", type=float, default=0.0,
                        help="Cost-aware latency penalty weight (Pillar 3, e.g. 0.08)")
    parser.add_argument("--backbone_costs", type=str, default="",
                        help="Measured backbone latencies e.g. qwen2p5_3b:6.6,llama3p2_3b:7.9,phi3p5_mini:16.4,gemma2_2b:47.8")
    parser.add_argument("--use_strategy_cost", type=int, default=0,
                        help="1=include 2D strategy cost multipliers in latency/cost calculations")
    parser.add_argument("--strategy_costs", type=str, default="",
                        help="Strategy cost multipliers e.g. raw:1.0,summary:1.05,sc:1.15,cot:1.2,react_reflect:1.25,mad:1.3")
    parser.add_argument("--graph_build_sec", type=float, default=-1.0,
                        help="Measured graph build time in sec/query (<0 = auto from graph_llm_calls & dataset)")

    # Pool pruning controls (masked over 24-node graph for full checkpoint/graph compatibility)
    parser.add_argument("--exclude_backbones", type=str, default="",
                        help="Comma-separated backbone IDs to prune, e.g. gemma2_2b")
    parser.add_argument("--exclude_roles", type=str, default="",
                        help="Comma-separated role IDs to prune, e.g. mad,summary")
    parser.add_argument("--allowed_agents_file", type=str, default="",
                        help="JSON file listing allowed agent IDs (e.g. from val-guided pruning)")
    parser.add_argument("--resource_eval", type=int, default=0,
                        help="1=evaluate Entropy-Gated & Early-Exit Cascade strategies in --eval_only")

    # Pillar 3 & 4 inference controls: Diversity-Aware Selection, Adaptive Top-p, Filtered Hybrid MBR
    parser.add_argument("--topk_eval", type=int, default=24)
    parser.add_argument("--diversity_alpha", type=float, default=0.0,
                        help="Soft cross-backbone diversity decay during Top-K / Adaptive selection (e.g. 0.4)")
    parser.add_argument("--cost_beta", type=float, default=0.0,
                        help="Optional inference-time cost preference exponent")
    parser.add_argument("--agg_mode", type=str, choices=["exact", "mbr_f1", "mbr_hybrid"], default="exact",
                        help="'exact'=Baseline vote; 'mbr_f1'=Expected-F1 MBR; 'mbr_hybrid'=F1+Semantic MBR")
    parser.add_argument("--mbr_embed_model", type=str, default="intfloat/multilingual-e5-base")
    parser.add_argument("--mbr_beta", type=float, default=0.30, help="Semantic similarity weight in mbr_hybrid")
    parser.add_argument("--mbr_exact_bonus", type=float, default=0.12)
    parser.add_argument("--mbr_len_penalty", type=float, default=0.02)

    parser.add_argument("--adaptive_pareto", type=int, default=0,
                        help="1=run Adaptive Top-p Pareto sweep in --eval_only")
    parser.add_argument("--adaptive_k_min", type=int, default=1)
    parser.add_argument("--adaptive_k_max", type=int, default=12)
    parser.add_argument("--graph_llm_calls", type=int, default=0,
                        help="Number of LLM calls used to build graph (0 for KG-ZeroLLM, 24 for KG-LLM-24)")
    parser.add_argument("--pred_top_p", type=float, default=0.50,
                        help="Adaptive top_p operating point for saving per-example error analysis predictions")
    parser.add_argument("--eval_no_qtype", type=int, default=0,
                        help="1=strip question_type during eval to verify zero oracle reliance")

    # Dataset name (supports multi-dataset like hotpotqa+newsqa, vimqa, viquad)
    parser.add_argument("--dataset", type=str, default=None)
    parser.add_argument("--resume", type=str, default="")

    # Eval control
    parser.add_argument("--eval_allow_llm", type=int, default=1)
    parser.add_argument("--eval_only", action="store_true")
    parser.add_argument("--eval_split", type=str, choices=["val", "test", "both"], default="test")

    # Legacy flags kept for compatibility
    parser.add_argument("--lambda_skill_l1", type=float, default=2e-4)
    parser.add_argument("--lambda_skill_orth", type=float, default=1e-4)
    parser.add_argument("--type_label_smoothing", type=float, default=0.05)
    parser.add_argument("--use_instance_norm", type=int, default=1)
    parser.add_argument("--verbose", type=int, default=1)
    parser.add_argument("--debug_every", type=int, default=50)
    parser.add_argument("--debug_every_eval", type=int, default=100)
    parser.add_argument("--log_p_task_topk", type=int, default=5)
    parser.add_argument("--log_agents_topk", type=int, default=5)

    args = parser.parse_args()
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
    print(f"[ckpt] loading checkpoint from: {ckpt_path}")

    if "model_cfg" in ckpt:
        cfg = dict(ckpt["model_cfg"])
        trainer.model_cfg = cfg
        trainer.metadata = cfg.get("metadata", trainer.metadata)
        trainer.allowed_edge_types = set(trainer.metadata[1])
        trainer.model = build_router_model(**cfg).to(trainer.device)
        print(f"[ckpt] rebuilt model from saved model_cfg: arch={cfg.get('arch')}")
    elif "metadata" in ckpt:
        trainer.metadata = ckpt["metadata"]
        trainer.allowed_edge_types = set(trainer.metadata[1])
        cfg = dict(trainer.model_cfg)
        cfg["metadata"] = trainer.metadata
        trainer.model = build_router_model(**cfg).to(trainer.device)
        print("[ckpt] rebuilt model with ckpt metadata")

    state = ckpt["model"]
    if any(k.startswith("module.") for k in state.keys()):
        state = {k.replace("module.", ""): v for k, v in state.items()}
    missing, unexpected = trainer.model.load_state_dict(state, strict=False)
    print("[ckpt] load_state_dict -> missing:", missing, "unexpected:", unexpected)


def main():
    args = parse_args()
    set_seed(int(args.seed))
    print(f"[Seed] Fixed random seed = {args.seed}")
    os.makedirs(args.out_dir, exist_ok=True)

    trainer = Trainer(args)

    val_graphs = load_pyg_multi(args.val_pt_path)
    test_graphs = load_pyg_multi(args.test_pt_path)
    print(f"[Datasets] train={len(trainer.graphs)} | val={len(val_graphs)} | test={len(test_graphs)}")

    # ====================== EVAL ONLY ======================
    if args.eval_only:
        if not (args.resume and os.path.exists(args.resume)):
            raise FileNotFoundError(f"[eval_only] checkpoint not found: {args.resume}")
        _load_ckpt_into_trainer(trainer, args.resume)

        topk_results_path = os.path.join(args.out_dir, "eval_only_topk1_24_results.jsonl")
        pareto_results_path = os.path.join(args.out_dir, "eval_only_adaptive_pareto.jsonl")
        pred_save_path = os.path.join(args.out_dir, "eval_only_test_predictions.jsonl")
        resource_results_path = os.path.join(args.out_dir, "eval_only_resource_strategies.jsonl")
        cascade_pred_path = os.path.join(args.out_dir, "eval_only_cascade_predictions.jsonl")
        for p in [topk_results_path, pareto_results_path, resource_results_path]:
            if os.path.exists(p):
                os.remove(p)

        ks = list(range(1, 25))
        adaptive_ps = [0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00] if bool(args.adaptive_pareto) else None
        do_res_eval = bool(getattr(args, "resource_eval", 0))
        allow_llm = bool(args.eval_allow_llm)
        t_eval0 = time.time()

        with open(topk_results_path, "a", encoding="utf-8") as f:
            if args.eval_split in ("val", "both"):
                val_recs, _, val_pareto, _ = trainer.evaluate_topk_sweep(
                    val_graphs, args.val_json_dir, ks=ks, split_name="val",
                    allow_new_llm=allow_llm, adaptive_ps=adaptive_ps,
                    graph_llm_calls=int(args.graph_llm_calls),
                    run_resource_eval=False,
                )
                for rec in val_recs:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    if rec["topk"] in (1, 3, 5, 10, 24):
                        print(f"[eval_only][val]  K={rec['topk']:2d} EM={rec['EM']:.4f} F1={rec['F1']:.4f} lat={rec['avg_latency_frac']:.2%}")
                if val_pareto:
                    with open(pareto_results_path, "a", encoding="utf-8") as pf:
                        for pr in val_pareto:
                            pf.write(json.dumps(pr, ensure_ascii=False) + "\n")

            if args.eval_split in ("test", "both"):
                test_recs, per_agent_metrics, test_pareto, test_res = trainer.evaluate_topk_sweep(
                    test_graphs, args.test_json_dir, ks=ks, split_name="test",
                    allow_new_llm=allow_llm, adaptive_ps=adaptive_ps,
                    graph_llm_calls=int(args.graph_llm_calls),
                    save_pred_path=pred_save_path,
                    pred_top_p=float(args.pred_top_p),
                    run_resource_eval=do_res_eval,
                    save_cascade_pred_path=cascade_pred_path if do_res_eval else "",
                )
                for rec in test_recs:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    if rec["topk"] in (1, 3, 5, 10, 24):
                        print(
                            f"[eval_only][test] K={rec['topk']:2d} EM={rec['EM']:.4f} F1={rec['F1']:.4f} "
                            f"lat={rec['avg_latency_frac']:.2%} ({rec['avg_latency_sec']:.2f}s/q) tok={rec['avg_est_tokens']:.0f}"
                        )
                f.write(json.dumps({"split": "test", "topk": "per_agent", "per_agent_metrics": per_agent_metrics}, ensure_ascii=False) + "\n")

                if test_pareto:
                    with open(pareto_results_path, "a", encoding="utf-8") as pf:
                        for pr in test_pareto:
                            pf.write(json.dumps(pr, ensure_ascii=False) + "\n")
                            if pr["top_p"] in (0.30, 0.50, 0.70, 0.90):
                                print(
                                    f"[pareto][test] p={pr['top_p']:.2f} | EM={pr['EM']:.4f} F1={pr['F1']:.4f} "
                                    f"| avg_k={pr['avg_k']:.2f} (bb={pr['avg_unique_bb']:.2f}) "
                                    f"| lat={pr['avg_latency_frac']:.2%} ({pr['avg_latency_sec']:.2f}s/q) "
                                    f"| calls={pr['avg_total_llm_calls']:.1f}"
                                )

                if test_res:
                    with open(resource_results_path, "a", encoding="utf-8") as rf:
                        for rr in test_res:
                            rf.write(json.dumps(rr, ensure_ascii=False) + "\n")
                    best_ent = max(
                        (r for r in test_res if r["strategy"] == "entropy_gated"),
                        key=lambda x: x["F1"],
                        default=None,
                    )
                    best_cas = max(
                        (r for r in test_res if r["strategy"] == "early_exit_cascade"),
                        key=lambda x: x["F1"],
                        default=None,
                    )
                    if best_ent:
                        print(
                            f"[resource][entropy_gated] best F1={best_ent['F1']:.4f} EM={best_ent['EM']:.4f} "
                            f"| avg_k={best_ent['avg_k']:.2f} | lat={best_ent['avg_latency_sec']:.2f}s/q "
                            f"| calls={best_ent['avg_total_llm_calls']:.1f}"
                        )
                    if best_cas:
                        print(
                            f"[resource][cascade]       best F1={best_cas['F1']:.4f} EM={best_cas['EM']:.4f} "
                            f"| avg_k={best_cas['avg_k']:.2f} (exit={best_cas['early_exit_rate']:.1%}) "
                            f"| lat={best_cas['avg_latency_sec']:.2f}s/q | calls={best_cas['avg_total_llm_calls']:.1f}"
                        )

        eval_pure_sec = time.time() - t_eval0
        tlog = os.environ.get("AGENTROUTER_TIMING_LOG", "").strip()
        if tlog:
            with open(tlog, "a", encoding="utf-8") as tf:
                tf.write(json.dumps({"stage": "phase3_eval_only", "pure_sec": round(eval_pure_sec, 3)}) + "\n")
        print(f"[eval_only] Done in {eval_pure_sec:.2f}s -> {topk_results_path}")
        return

    # ====================== Train + Eval ======================
    ckpt_path = os.path.join(args.out_dir, "router.ckpt.pt")
    start_ep = 1
    best_val_score = -1.0
    best_val_f1 = -1.0
    best_val_em = -1.0
    best_val_epoch = 0

    if getattr(args, "resume", "") and os.path.exists(args.resume):
        _load_ckpt_into_trainer(trainer, args.resume)
        ckpt = _torch_load_compat(args.resume)
        if "opt" in ckpt:
            try:
                trainer.opt.load_state_dict(ckpt["opt"])
            except Exception as e:
                print("[resume] optimizer restore skipped:", repr(e))
        start_ep = int(ckpt.get("epoch", 0)) + 1
        best_val_f1 = float(ckpt.get("metrics", {}).get("val_F1", -1.0))
        best_val_em = float(ckpt.get("metrics", {}).get("val_EM", -1.0))
        best_val_score = float(ckpt.get("metrics", {}).get("val_select_score", best_val_f1))
        best_val_epoch = int(ckpt.get("epoch", 0)) if best_val_f1 >= 0 else 0

    metrics_path = os.path.join(args.out_dir, "epoch_train_log.jsonl")
    if start_ep == 1 and os.path.exists(metrics_path):
        os.remove(metrics_path)

    t_train0 = time.time()
    for ep in range(start_ep, args.epochs + 1):
        avg_loss, avg_em, avg_f1 = trainer.train(trainer.graphs, args.json_dir)
        val_em, val_f1 = trainer.evaluate(
            val_graphs, args.val_json_dir, split_name="val",
            allow_new_llm=bool(args.eval_allow_llm), write_logs=False,
        )
        val_exp_f1 = float(trainer.last_expected_f1)
        test_em, test_f1 = trainer.evaluate(
            test_graphs, args.test_json_dir, split_name="test",
            allow_new_llm=bool(args.eval_allow_llm), write_logs=False,
        )

        select_score = val_exp_f1 if args.val_metric == "expected_f1" else val_f1
        tag = ""
        if select_score > best_val_score + 1e-12:
            torch.save(
                {
                    "model": trainer.model.state_dict(),
                    "opt": trainer.opt.state_dict(),
                    "args": vars(args),
                    "model_cfg": trainer.model_cfg,
                    "epoch": ep,
                    "metadata": trainer.metadata,
                    "metrics": {
                        "train_loss": avg_loss,
                        "train_EM": avg_em,
                        "train_F1": avg_f1,
                        "val_EM": val_em,
                        "val_F1": val_f1,
                        "val_exp_F1": val_exp_f1,
                        "val_select_score": select_score,
                        "test_EM": test_em,
                        "test_F1": test_f1,
                    },
                },
                ckpt_path,
            )
            best_val_score = select_score
            best_val_f1 = val_f1
            best_val_em = val_em
            best_val_epoch = ep
            tag = " [BEST]"

        print(
            f"[Ep {ep:02d}/{args.epochs}] loss={avg_loss:.4f} | Tr F1={avg_f1:.3f} | "
            f"Val F1={val_f1:.3f} (exp={val_exp_f1:.4f}) | Test EM={test_em:.3f} F1={test_f1:.3f}{tag}"
        )
        rec = {
            "epoch": ep,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
            "train_loss": avg_loss,
            "train_EM": avg_em,
            "train_F1": avg_f1,
            "val_EM": val_em,
            "val_F1": val_f1,
            "val_exp_F1": val_exp_f1,
            "test_EM": test_em,
            "test_F1": test_f1,
            "topk_eval": args.topk_eval,
            "val_metric": args.val_metric,
        }
        with open(metrics_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"[DONE] Best VAL ({args.val_metric}={best_val_score:.4f}, F1={best_val_f1:.4f}) @ epoch {best_val_epoch}.")
    if os.path.exists(ckpt_path):
        _load_ckpt_into_trainer(trainer, ckpt_path)
    final_test_em, final_test_f1 = trainer.evaluate(
        test_graphs, args.test_json_dir, split_name="test",
        allow_new_llm=bool(args.eval_allow_llm), write_logs=True,
    )
    train_pure_sec = time.time() - t_train0
    tlog = os.environ.get("AGENTROUTER_TIMING_LOG", "").strip()
    if tlog:
        with open(tlog, "a", encoding="utf-8") as tf:
            tf.write(json.dumps({"stage": "phase3_train", "pure_sec": round(train_pure_sec, 3)}) + "\n")
    print(f"[FINAL TEST (best-val ckpt @ ep {best_val_epoch})] EM={final_test_em:.4f} F1={final_test_f1:.4f} (pure_train={train_pure_sec:.2f}s)")


if __name__ == "__main__":
    main()
