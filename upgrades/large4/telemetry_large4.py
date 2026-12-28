# -*- coding: utf-8 -*-
"""
Step 1 Telemetry Runner for Colab Pro L4 (24GB VRAM).

Measures REAL wall-clock latency (s/call), prompt/completion tokens, and peak VRAM
sequentially across the 3 vLLM models (`qwen2p5_7b`, `llama3_8b`, `gpt_oss_20b`)
on 50 stratified questions/dataset (200 total) x 4 prompt styles (`raw`, `cot`, `react_reflect`, `summary`).

Each model runs in its OWN isolated subprocess so 100% of VRAM is freed between models.
Reports BOTH `max_vram_gb` (sequential batch peak) and `sum_vram_gb` (estimated co-located online sum).

Usage (on Colab Pro L4):
  python upgrades/large4/telemetry_large4.py --out telemetry_large4.json [--n-per-task 50]
  python upgrades/large4/telemetry_large4.py --dry-run --out /tmp/tel_dry.json
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
IMP = REPO / "improved"
sys.path.insert(0, str(IMP))
sys.path.insert(0, str(IMP / "scripts"))

from agentrouter_train.batch_prompts import KIND_CFG, agent_id, direct_messages  # noqa: E402
from agentrouter_train.llm import OpenAILLM  # noqa: E402
import colab_vllm_runner as cvr  # noqa: E402

TEL_MODELS = ("qwen2p5_7b", "llama3_8b", "gpt_oss_20b")
TEL_PROMPTS = ("raw", "cot", "react_reflect", "summary")
TASKS = ("hotpotqa", "newsqa", "vimqa", "viquad")


def _sample_stratified(df: pd.DataFrame, n: int, seed: int = 42) -> pd.DataFrame:
    if len(df) <= n:
        return df.reset_index(drop=True)
    # Stratify by question length quartile to reflect realistic variance
    q_len = df["question"].astype(str).str.len()
    bins = pd.qcut(q_len, q=min(5, len(df)), labels=False, duplicates="drop")
    parts = []
    rng = np.random.default_rng(seed)
    per_bin = max(1, n // max(bins.nunique(), 1))
    for _, grp in df.groupby(bins):
        take = min(len(grp), per_bin)
        idx = rng.choice(grp.index.to_numpy(), size=take, replace=False)
        parts.append(df.loc[idx])
    out = pd.concat(parts).drop_duplicates(subset=["qid"])
    if len(out) < n:
        rem = df[~df["qid"].isin(out["qid"])]
        extra = rem.sample(n=min(n - len(out), len(rem)), random_state=seed)
        out = pd.concat([out, extra])
    return out.iloc[:n].reset_index(drop=True)


def _worker_measure_model(llm_key: str, n_per_task: int, out_part: Path, dry_run: bool = False) -> None:
    cfg = dict(cvr.PAPER_MODELS[llm_key])
    roles = cvr.load_roles()
    is_harmony = bool(cfg.get("harmony", False))
    no_system = bool(cfg.get("no_system_role", False))

    if dry_run:
        res = {
            "model": llm_key,
            "hf": cfg["hf"],
            "dry_run": True,
            "load_sec": 0.0,
            "peak_vram_gb": 0.0,
            "mean_latency_sec": 0.0,
            "by_lang": {},
            "by_prompt": {},
            "by_lang_prompt": {},
        }
        out_part.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"[DRY-RUN] {llm_key} OK -> {out_part}")
        return

    import torch
    from vllm import LLM, SamplingParams

    torch.cuda.reset_peak_memory_stats()
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    total_vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)) if torch.cuda.is_available() else 0.0

    print(f"\n=== TELEMETRY: loading {llm_key} ({cfg['hf']}) on {gpu_name} ({total_vram_gb:.1f} GB) ===", flush=True)
    t_load = time.time()
    llm_kwargs: Dict[str, Any] = {
        "model": cfg["hf"],
        "dtype": cfg["dtype"],
        "max_model_len": int(cfg["max_model_len"]),
        "gpu_memory_utilization": float(cfg["gpu_memory_utilization"]),
        "enable_prefix_caching": True,
        "enforce_eager": bool(cfg.get("enforce_eager", False)),
        "trust_remote_code": True,
    }
    engine = LLM(**llm_kwargs)
    tokenizer = engine.get_tokenizer()
    load_sec = time.time() - t_load
    vram_loaded_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)

    # Warmup (2 dummy calls so CUDA kernels / Harmony formatting are warmed)
    warmup_sp = SamplingParams(temperature=0.0, max_tokens=16)
    _ = engine.generate(["Hello, answer 2+2:"], warmup_sp)

    records = []
    for task in TASKS:
        lang = cvr.TASK_LANG[task]
        q_df = pd.read_parquet(REPO / "data" / "questions" / "validation" / task / "questions.parquet")
        sample_df = _sample_stratified(q_df, n_per_task, seed=42)
        max_new = 256 if is_harmony else int(KIND_CFG["direct"]["max_tokens"][lang])
        max_prompt = int(cfg["max_model_len"]) - max_new - 64
        prefix = "" if is_harmony else str(KIND_CFG["direct"]["prefix"])
        stops = None if is_harmony else list(KIND_CFG["direct"]["stop"])
        sp = SamplingParams(temperature=0.3, max_tokens=max_new, stop=stops)

        for sid in TEL_PROMPTS:
            prompts = []
            for row in sample_df.itertuples(index=False):
                question = str(row.question or "")
                reading = str(getattr(row, "reading", "") or getattr(row, "context", "") or "")
                role = roles[lang][agent_id("qwen2p5_3b", sid)]
                system, user = direct_messages(lang, role["role"], role["prompt"], question, reading)
                msgs = OpenAILLM._build_messages(cfg["hf"], system, user)
                msgs = cvr._merge_system_if_needed(msgs, no_system)
                prompts.append(cvr.render_prompt(tokenizer, msgs, prefix, max_prompt, is_harmony))

            # Measure batched throughput latency (s/call)
            t0 = time.time()
            v_outs = engine.generate(prompts, sp)
            elapsed = time.time() - t0
            tin = float(np.mean([len(o.prompt_token_ids) for o in v_outs]))
            tout = float(np.mean([len(o.outputs[0].token_ids) for o in v_outs]))
            lat_batch = elapsed / max(len(prompts), 1)

            # Single-query latency probe (first 5 queries sequentially for online latency estimate)
            probe_times = []
            for pp in prompts[:5]:
                tp = time.time()
                _ = engine.generate([pp], sp)
                probe_times.append(time.time() - tp)
            lat_single = float(np.median(probe_times)) if probe_times else lat_batch

            records.append(
                {
                    "task": task,
                    "lang": lang,
                    "prompt": sid,
                    "n": len(prompts),
                    "elapsed_sec": round(elapsed, 3),
                    "latency_batch_sec": round(lat_batch, 4),
                    "latency_single_sec": round(lat_single, 4),
                    "prompt_tokens": round(tin, 1),
                    "completion_tokens": round(tout, 1),
                }
            )
            print(f"  [{llm_key}] {task:8s} | {sid:13s} | batch={lat_batch:.3f}s/q | single={lat_single:.3f}s/q | Tin={tin:.0f} Tout={tout:.1f}", flush=True)

    # Also measure real nvidia-smi peak/allocated VRAM (vLLM reserves KV cache separately from torch allocator)
    peak_alloc_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    smi_used_gb = 0.0
    try:
        smi = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True).strip()
        smi_used_gb = float(smi.splitlines()[0]) / 1024.0
    except Exception:
        pass

    df_r = pd.DataFrame(records)
    by_lang = {
        lg: {
            "latency_sec": round(float(g["latency_single_sec"].mean()), 4),
            "latency_batch_sec": round(float(g["latency_batch_sec"].mean()), 4),
            "prompt_tokens": round(float(g["prompt_tokens"].mean()), 1),
            "completion_tokens": round(float(g["completion_tokens"].mean()), 1),
        }
        for lg, g in df_r.groupby("lang")
    }
    by_prompt = {
        pr: {
            "latency_sec": round(float(g["latency_single_sec"].mean()), 4),
            "latency_batch_sec": round(float(g["latency_batch_sec"].mean()), 4),
            "prompt_tokens": round(float(g["prompt_tokens"].mean()), 1),
            "completion_tokens": round(float(g["completion_tokens"].mean()), 1),
        }
        for pr, g in df_r.groupby("prompt")
    }
    by_lp = {
        f"{r['lang']}:{r['prompt']}": round(float(r["latency_single_sec"]), 4)
        for r in df_r.groupby(["lang", "prompt"], as_index=False)["latency_single_sec"].mean().to_dict("records")
    }
    out = {
        "model": llm_key,
        "hf": cfg["hf"],
        "gpu": gpu_name,
        "total_vram_gb": round(total_vram_gb, 2),
        "load_sec": round(load_sec, 1),
        "vram_loaded_gb": round(vram_loaded_gb, 2),
        "peak_vram_alloc_gb": round(peak_alloc_gb, 2),
        "peak_vram_gb": round(max(peak_alloc_gb, smi_used_gb), 2),
        "mean_latency_sec": round(float(df_r["latency_single_sec"].mean()), 4),
        "mean_latency_batch_sec": round(float(df_r["latency_batch_sec"].mean()), 4),
        "by_lang": by_lang,
        "by_prompt": by_prompt,
        "by_lang_prompt": by_lp,
        "details": records,
    }
    out_part.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[SAVED] {llm_key} telemetry -> {out_part} (peak_VRAM={out['peak_vram_gb']:.2f} GB)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-per-task", type=int, default=50)
    ap.add_argument("--models", default=",".join(TEL_MODELS))
    ap.add_argument("--worker-model", default="", help="Internal: measure a single model in isolated subprocess")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if args.worker_model:
        _worker_measure_model(args.worker_model, args.n_per_task, out_path, dry_run=args.dry_run)
        return

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    parts_dir = out_path.parent / "_telemetry_parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    model_results: Dict[str, Any] = {}
    for m in models:
        pf = parts_dir / f"{m}.json"
        cmd = [sys.executable, "-u", __file__, "--worker-model", m, "--n-per-task", str(args.n_per_task), "--out", str(pf)]
        if args.dry_run:
            cmd.append("--dry-run")
        subprocess.run(cmd, check=True)
        model_results[m] = json.loads(pf.read_text(encoding="utf-8"))

    vrams = [v.get("peak_vram_gb", 0.0) for v in model_results.values()]
    summary = {
        "n_per_task": args.n_per_task,
        "prompts": list(TEL_PROMPTS),
        "tasks": list(TASKS),
        "max_vram_gb": round(float(max(vrams, default=0.0)), 2),
        "sum_vram_gb": round(float(sum(vrams)), 2),
        "note": "max_vram_gb = sequential batch peak on 1 GPU; sum_vram_gb = estimated VRAM if co-located concurrently.",
        "models": model_results,
    }
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[DONE] Combined telemetry -> {out_path} | max_VRAM={summary['max_vram_gb']} GB | sum_VRAM={summary['sum_vram_gb']} GB")


if __name__ == "__main__":
    main()
