# -*- coding: utf-8 -*-
"""
Offline vLLM batch runner for Colab Pro (A100 & L4) covering the 4 original AgentRouter paper models:
  - A100 (40GB/80GB): mixtral_8x7b  (TheBloke/Mixtral-8x7B-Instruct-v0.1-AWQ)
  - L4   (24GB):      qwen2p5_7b    (Qwen/Qwen2.5-7B-Instruct)
                      llama3_8b     (unsloth/llama-3-8b-Instruct)
                      gpt_oss_20b   (openai/gpt-oss-20b)

Supports:
  - Phase 1 (`links` / llm-1): 6 strategy entity-selection calls per question -> `kg_links_{llm}.parquet`
  - Phase 2 (`answers`):       6 direct strategy QA calls per question      -> `agent_answers_{llm}.parquet`
  - Auto-resume per (model, task, phase): skips already-completed shards cleanly.
  - `--merge`: combines all 4 models' shards into repo-standard `agent_answers.parquet`, `kg_links.parquet`, `folds.csv`.
"""

from __future__ import annotations

import pyarrow  # noqa: F401  (import before torch on Windows/Linux safety)

import argparse
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pandas as pd

REPO = Path(__file__).resolve().parent.parent.parent
IMP = REPO / "improved"
sys.path.insert(0, str(IMP))
sys.path.insert(0, str(IMP / "scripts"))

from agentrouter_train.batch_prompts import (  # noqa: E402
    KIND_CFG,
    SETTINGS,
    agent_id,
    direct_messages,
    finish_reply,
    parse_answer,
)
from agentrouter_train.llm import OpenAILLM  # noqa: E402
from benchmark_paper_vs_improved import fast_extract_entities_and_edges  # noqa: E402
from graph_build.agents import STRATEGY_TEMPLATES, link_messages  # noqa: E402

TASKS: Tuple[str, ...] = ("hotpotqa", "newsqa", "vimqa", "viquad")
TASK_LANG: Dict[str, str] = {"hotpotqa": "en", "newsqa": "en", "vimqa": "vi", "viquad": "vi"}

PAPER_MODELS: Dict[str, Dict[str, Any]] = {
    "mixtral_8x7b": {
        "hf": "TheBloke/Mixtral-8x7B-Instruct-v0.1-AWQ",
        "quantization": "awq_marlin",
        "dtype": "half",
        "max_model_len": 4096,
        "gpu_memory_utilization": 0.90,
        "no_system_role": True,
        "l4_gguf_repo": "TheBloke/Mixtral-8x7B-Instruct-v0.1-GGUF",
        "l4_gguf_file": "mixtral-8x7b-instruct-v0.1.Q3_K_S.gguf",
        "l4_tokenizer": "TheBloke/Mixtral-8x7B-Instruct-v0.1-AWQ",
        "l4_max_model_len": 3072,
        "desc": (
            "Behavioral profile for emulation:\n"
            "- Architecture: Mixtral 8x7B sparse MoE instruction-tuned\n"
            "- Priorities: broad recall across multi-hop facts and bridge entities\n"
            "- Style: concise JSON entity selection"
        ),
    },
    "qwen2p5_7b": {
        "hf": "Qwen/Qwen2.5-7B-Instruct",
        "quantization": None,
        "dtype": "bfloat16",
        "max_model_len": 6144,
        "gpu_memory_utilization": 0.90,
        "no_system_role": False,
        "desc": (
            "Behavioral profile for emulation:\n"
            "- Architecture: Qwen 2.5 7B instruction-tuned\n"
            "- Priorities: coverage-first then deduplicate; strong structured JSON adherence\n"
            "- Style: crisp structured outputs; emphasize relation-linked tags"
        ),
    },
    "llama3_8b": {
        "hf": "unsloth/llama-3-8b-Instruct",
        "quantization": None,
        "dtype": "bfloat16",
        "max_model_len": 6144,
        "gpu_memory_utilization": 0.90,
        "no_system_role": False,
        "desc": (
            "Behavioral profile for emulation:\n"
            "- Architecture: Llama 3 8B instruction-tuned\n"
            "- Priorities: strict instruction following; prioritize question-mentioned entities\n"
            "- Style: exact schema output; zero hallucinations"
        ),
    },
    "gpt_oss_20b": {
        "hf": "openai/gpt-oss-20b",
        "quantization": None,  # natively MXFP4 quantized (~13.8 GB VRAM on L4/A100)
        "dtype": "bfloat16",
        "max_model_len": 4096,
        "gpu_memory_utilization": 0.90,
        "no_system_role": False,
        "harmony": True,
        "desc": (
            "Behavioral profile for emulation:\n"
            "- Architecture: GPT-OSS 20B MoE instruction-tuned\n"
            "- Priorities: deep logical planning distilled to final bridge entity list\n"
            "- Style: verifiable structured JSON output"
        ),
    },
}

STRAT_BY_SID = {s["sid"]: s for s in STRATEGY_TEMPLATES}


def load_roles() -> Dict[str, Dict[str, Dict[str, Any]]]:
    roles: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for lang, fname in (("en", "roles.json"), ("vi", "roles_vi.json")):
        path = IMP / "prompts" / fname
        with open(path, encoding="utf-8") as f:
            roles[lang] = {a["id"]: a for a in json.load(f)}
    return roles


def _merge_system_if_needed(msgs: List[Dict[str, str]], no_system: bool) -> List[Dict[str, str]]:
    if not no_system:
        return msgs
    if len(msgs) >= 2 and msgs[0]["role"] == "system":
        return [{"role": "user", "content": f"{msgs[0]['content']}\n\n{msgs[1]['content']}"}] + msgs[2:]
    return msgs


def _strip_harmony(text: str) -> str:
    """If gpt-oss outputs Harmony channel markers, extract the final channel content."""
    if "<|channel|>final<|message|>" in text:
        text = text.split("<|channel|>final<|message|>")[-1]
    text = re.sub(r"<\|[^|]+\|>", "", text)
    return text.strip()


def render_prompt(tokenizer, msgs: List[Dict[str, str]], prefix: str, max_prompt_tokens: int, is_harmony: bool) -> str:
    try:
        text = tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, date_string="26 Jul 2024"
        )
    except TypeError:
        text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    # For Harmony reasoning models (gpt-oss-20b), do not force raw JSON prefix before channel header
    if not is_harmony and prefix:
        text = text + prefix

    ids = tokenizer.encode(text, add_special_tokens=False)
    if len(ids) > max_prompt_tokens:
        # Keep the start (instructions) and end (question + suffix) cleanly
        head = max_prompt_tokens // 3
        tail = max_prompt_tokens - head
        ids = ids[:head] + ids[-tail:]
        text = tokenizer.decode(ids, skip_special_tokens=False)
    return text


def build_link_prompts(
    df: pd.DataFrame,
    task: str,
    llm_key: str,
    cfg: Dict[str, Any],
    tokenizer,
) -> Tuple[List[str], List[Tuple[str, str]]]:
    lang = TASK_LANG[task]
    is_harmony = bool(cfg.get("harmony", False))
    no_system = bool(cfg.get("no_system_role", False))
    max_new = 384 if is_harmony else int(KIND_CFG["links"]["max_tokens"][lang])
    max_prompt = int(cfg["max_model_len"]) - max_new - 32
    prefix = "" if is_harmony else str(KIND_CFG["links"]["prefix"])

    prompts: List[str] = []
    meta_rows: List[Tuple[str, str]] = []

    for row in df.itertuples(index=False):
        qid = str(row.qid)
        question = str(row.question or "")
        reading = str(getattr(row, "reading", "") or getattr(row, "context", "") or "")
        ents_raw, _, triples = fast_extract_entities_and_edges(reading)
        ent_nodes = [e for e in ents_raw if e.get("type") != "REL"]
        names = [str(e["id"]) for e in ent_nodes]
        q_low = question.lower()
        ent_meta = {
            str(e["id"]): {
                "type": e.get("type", "ENT"),
                "mentions": int(e.get("mentions", 1)),
                "is_qhit": int(str(e["id"]).lower() in q_low),
                "is_support": 0,
            }
            for e in ent_nodes
        }

        for sid in SETTINGS:
            st = STRAT_BY_SID[sid]
            aid = f"BACKBONE::{llm_key}::AGENT::{sid}"
            agent = {
                "id": aid,
                "role": st["role"],
                "strategy": sid,
                "top_k": int(st["top_k"]),
                "backbone_desc": cfg["desc"],
            }
            msgs = link_messages(agent, question, reading, names, ent_meta, triples, int(st["top_k"]), cfg["hf"], lang)
            msgs = _merge_system_if_needed(msgs, no_system)
            prompts.append(render_prompt(tokenizer, msgs, prefix, max_prompt, is_harmony))
            meta_rows.append((qid, aid))
    return prompts, meta_rows


def build_answer_prompts(
    df: pd.DataFrame,
    task: str,
    llm_key: str,
    cfg: Dict[str, Any],
    roles: Dict[str, Dict[str, Dict[str, Any]]],
    tokenizer,
) -> Tuple[List[str], List[Tuple[str, str]]]:
    lang = TASK_LANG[task]
    is_harmony = bool(cfg.get("harmony", False))
    no_system = bool(cfg.get("no_system_role", False))
    max_new = 256 if is_harmony else int(KIND_CFG["direct"]["max_tokens"][lang])
    max_prompt = int(cfg["max_model_len"]) - max_new - 32
    prefix = "" if is_harmony else str(KIND_CFG["direct"]["prefix"])

    prompts: List[str] = []
    meta_rows: List[Tuple[str, str]] = []

    for row in df.itertuples(index=False):
        qid = str(row.qid)
        question = str(row.question or "")
        reading = str(getattr(row, "reading", "") or getattr(row, "context", "") or "")

        for sid in SETTINGS:
            role = roles[lang][agent_id("qwen2p5_3b", sid)]
            system, user = direct_messages(lang, role["role"], role["prompt"], question, reading)
            msgs = OpenAILLM._build_messages(cfg["hf"], system, user)
            msgs = _merge_system_if_needed(msgs, no_system)
            prompts.append(render_prompt(tokenizer, msgs, prefix, max_prompt, is_harmony))
            meta_rows.append((qid, sid))
    return prompts, meta_rows


def run_single_model(llm_key: str, tasks: List[str], phases: List[str], out_root: Path) -> None:
    import torch
    from vllm import LLM, SamplingParams

    cfg = dict(PAPER_MODELS[llm_key])
    roles = load_roles()
    is_harmony = bool(cfg.get("harmony", False))

    # Auto-detect VRAM: if Mixtral runs on 24GB GPU (e.g. L4), switch to Q3_K_S GGUF (~18.4 GB)
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)) if torch.cuda.is_available() else 0.0
    use_l4_gguf = bool(cfg.get("l4_gguf_repo")) and (0.0 < vram_gb < 32.0)
    if use_l4_gguf:
        cfg["max_model_len"] = int(cfg["l4_max_model_len"])
        print(f"[Auto-L4 Mode] Detected {vram_gb:.1f} GB VRAM -> using 3-bit GGUF {cfg['l4_gguf_file']} (~18.4 GB)", flush=True)

    # Check if all requested shards already exist -> skip loading model completely!
    todo = []
    for task in tasks:
        q_df = pd.read_parquet(REPO / "data" / "questions" / "validation" / task / "questions.parquet")
        expected_rows = len(q_df) * len(SETTINGS)
        parts_dir = out_root / task / "parts"
        parts_dir.mkdir(parents=True, exist_ok=True)
        for ph in phases:
            fname = f"kg_links_{llm_key}.parquet" if ph == "links" else f"agent_answers_{llm_key}.parquet"
            fpath = parts_dir / fname
            if fpath.exists():
                try:
                    n_have = len(pd.read_parquet(fpath, columns=["qid"]))
                    if n_have >= expected_rows:
                        print(f"[SKIP] {llm_key} | {task} | {ph} already complete ({n_have}/{expected_rows} rows)")
                        continue
                except Exception:
                    pass
            todo.append((task, ph, fpath, q_df))

    if not todo:
        print(f"[DONE] All requested phases for {llm_key} are already complete!")
        return

    print(f"\n================ LOADING {llm_key} ({cfg['hf']}) ================")
    t_load = time.time()
    if use_l4_gguf:
        from huggingface_hub import hf_hub_download

        gguf_path = hf_hub_download(repo_id=cfg["l4_gguf_repo"], filename=cfg["l4_gguf_file"])
        llm_kwargs: Dict[str, Any] = {
            "model": gguf_path,
            "tokenizer": cfg["l4_tokenizer"],
            "dtype": "half",
            "max_model_len": int(cfg["max_model_len"]),
            "gpu_memory_utilization": 0.94,
            "kv_cache_dtype": "fp8",
            "enable_prefix_caching": True,
            "enforce_eager": True,
            "trust_remote_code": True,
        }
    else:
        llm_kwargs = {
            "model": cfg["hf"],
            "dtype": cfg["dtype"],
            "max_model_len": int(cfg["max_model_len"]),
            "gpu_memory_utilization": float(cfg["gpu_memory_utilization"]),
            "enable_prefix_caching": True,
            "trust_remote_code": True,
        }
        if cfg.get("quantization"):
            llm_kwargs["quantization"] = cfg["quantization"]

    engine = LLM(**llm_kwargs)
    tokenizer = engine.get_tokenizer()
    print(f"[Loaded] {llm_key} ready in {time.time() - t_load:.1f}s", flush=True)

    for task, ph, fpath, q_df in todo:
        lang = TASK_LANG[task]
        t0 = time.time()
        print(f"\n[RUN] {llm_key} | {task} ({len(q_df)} qs) | phase={ph} ...", flush=True)

        if ph == "links":
            prompts, meta_rows = build_link_prompts(q_df, task, llm_key, cfg, tokenizer)
            max_toks = 384 if is_harmony else int(KIND_CFG["links"]["max_tokens"][lang])
            stops = None if is_harmony else list(KIND_CFG["links"]["stop"])
            sp = SamplingParams(temperature=0.0, max_tokens=max_toks, stop=stops)
            outputs = engine.generate(prompts, sp)

            records = []
            for (qid, aid), out in zip(meta_rows, outputs):
                cand = out.outputs[0]
                raw_txt = _strip_harmony(cand.text) if is_harmony else finish_reply("links", cand.text, cand.stop_reason)
                records.append(
                    {
                        "qid": qid,
                        "llm": llm_key,
                        "prompt": aid,
                        "selection": raw_txt,
                        "tokens_in": int(len(out.prompt_token_ids)),
                        "tokens_out": int(len(cand.token_ids)),
                        "cut_off": bool(cand.finish_reason == "length"),
                        "run_id": f"colab_{llm_key}",
                    }
                )
            pd.DataFrame(records).to_parquet(fpath, index=False)
            print(f"[SAVED] {fpath} ({len(records)} rows) in {time.time() - t0:.1f}s", flush=True)

        elif ph == "answers":
            prompts, meta_rows = build_answer_prompts(q_df, task, llm_key, cfg, roles, tokenizer)
            max_toks = 256 if is_harmony else int(KIND_CFG["direct"]["max_tokens"][lang])
            stops = None if is_harmony else list(KIND_CFG["direct"]["stop"])
            sp = SamplingParams(temperature=0.3, max_tokens=max_toks, stop=stops)
            outputs = engine.generate(prompts, sp)

            records = []
            for (qid, sid), out in zip(meta_rows, outputs):
                cand = out.outputs[0]
                if is_harmony:
                    full_reply = _strip_harmony(cand.text)
                else:
                    full_reply = finish_reply("direct", cand.text, cand.stop_reason)
                ans = parse_answer(full_reply, lang)
                if ans == "No answer" and is_harmony and full_reply:
                    # Fallback if Harmony model answered in plain text instead of JSON
                    ans = OpenAILLM._limit_words(full_reply.splitlines()[-1].strip().strip('"'), 25) or "No answer"
                records.append(
                    {
                        "qid": qid,
                        "llm": llm_key,
                        "prompt": sid,
                        "answer": ans,
                        "reasoning": "",
                        "tokens_in": int(len(out.prompt_token_ids)),
                        "tokens_out": int(len(cand.token_ids)),
                        "cut_off": bool(cand.finish_reason == "length"),
                        "run_id": f"colab_{llm_key}",
                    }
                )
            pd.DataFrame(records).to_parquet(fpath, index=False)
            print(f"[SAVED] {fpath} ({len(records)} rows) in {time.time() - t0:.1f}s", flush=True)


def merge_shards(tasks: List[str], out_root: Path) -> None:
    expected_llms = list(PAPER_MODELS.keys())
    for task in tasks:
        tdir = out_root / task
        pdir = tdir / "parts"
        ans_dfs, link_dfs = [], []
        missing = []
        for llm_key in expected_llms:
            ap = pdir / f"agent_answers_{llm_key}.parquet"
            lp = pdir / f"kg_links_{llm_key}.parquet"
            if ap.exists():
                ans_dfs.append(pd.read_parquet(ap))
            else:
                missing.append(str(ap))
            if lp.exists():
                link_dfs.append(pd.read_parquet(lp))
            else:
                missing.append(str(lp))

        if missing:
            raise FileNotFoundError(f"[{task}] Missing shards before merge:\n  " + "\n  ".join(missing))

        merged_ans = pd.concat(ans_dfs, ignore_index=True).sort_values(["qid", "llm", "prompt"]).reset_index(drop=True)
        merged_links = pd.concat(link_dfs, ignore_index=True).sort_values(["qid", "llm", "prompt"]).reset_index(drop=True)

        merged_ans.to_parquet(tdir / "agent_answers.parquet", index=False)
        merged_links.to_parquet(tdir / "kg_links.parquet", index=False)

        src_folds = REPO / "data" / "llm_answers" / "validation" / task / "folds.csv"
        if src_folds.exists():
            shutil.copy2(src_folds, tdir / "folds.csv")

        print(f"[MERGED] {task}: agent_answers={len(merged_ans)} rows, kg_links={len(merged_links)} rows")


def main() -> None:
    ap = argparse.ArgumentParser(description="Colab Pro vLLM runner for 4 AgentRouter paper models.")
    ap.add_argument("--model", choices=list(PAPER_MODELS.keys()), help="Single model key to run in this process")
    ap.add_argument("--phases", default="links,answers", help="Comma-separated: links,answers")
    ap.add_argument("--tasks", default="hotpotqa,newsqa,vimqa,viquad")
    ap.add_argument("--out-root", default=str(REPO / "data" / "llm_answers" / "paper_models" / "validation"))
    ap.add_argument("--merge", action="store_true", help="Merge all 4 models' shards into final parquet files")
    args = ap.parse_args()

    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    if args.merge:
        merge_shards(tasks, out_root)
        return

    if not args.model:
        ap.error("Specify --model <key> or --merge")

    phases = [p.strip() for p in args.phases.split(",") if p.strip()]
    run_single_model(args.model, tasks, phases, out_root)


if __name__ == "__main__":
    main()
