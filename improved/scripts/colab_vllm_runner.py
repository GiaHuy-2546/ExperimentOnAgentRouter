# -*- coding: utf-8 -*-
"""
Offline batch inference runner for Colab Pro (L4 24GB & A100 40/80GB) covering the 4 AgentRouter paper models:
  - mixtral_8x7b:
      * A100 (>= 32GB VRAM): vLLM with TheBloke/Mixtral-8x7B-Instruct-v0.1-AWQ (4-bit AWQ)
      * L4   (<  32GB VRAM): Ollama (llama.cpp CUDA + FlashAttention + Q8_0 KV cache + parallel=4)
                             with verified TheBloke/Mixtral-8x7B-Instruct-v0.1-GGUF / mixtral-8x7b-instruct-v0.1.Q3_K_M.gguf (18.96 GB)
  - qwen2p5_7b:   vLLM with Qwen/Qwen2.5-7B-Instruct (bf16, ~15.2 GB)
  - llama3_8b:    vLLM with unsloth/llama-3-8b-Instruct (bf16, ~16.0 GB)
  - gpt_oss_20b:  vLLM with openai/gpt-oss-20b (native MXFP4, ~13.8 GB, enforce_eager=True for L4 sm_89)

Supports:
  - Phase 1 (`links` / llm-1): 6 strategy entity-selection calls per question -> `kg_links_{llm}.parquet`
  - Phase 2 (`answers`):       6 direct strategy QA calls per question      -> `agent_answers_{llm}.parquet`
  - Auto-resume per (model, task, phase): skips already-completed shards cleanly.
  - `--merge`: combines all 4 models' shards into repo-standard `agent_answers.parquet`, `kg_links.parquet`, `folds.csv`.
  - `--dry-run`: builds prompts & validates templates/schemas without loading GPU weights.
"""

from __future__ import annotations

import pyarrow  # noqa: F401  (import before torch on Windows/Linux safety)

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

REPO = Path(__file__).resolve().parent.parent.parent
IMP = REPO / "improved"
sys.path.insert(0, str(IMP))

from agentrouter_train.batch_prompts import (  # noqa: E402
    KIND_CFG,
    SETTINGS,
    agent_id,
    direct_messages,
    finish_reply,
    parse_answer,
)
from agentrouter_train.llm import OpenAILLM  # noqa: E402
from agentrouter_train.text_utils import normalize_space  # noqa: E402
from graph_build.agents import STRATEGY_TEMPLATES, link_messages  # noqa: E402

TASKS: Tuple[str, ...] = ("hotpotqa", "newsqa", "vimqa", "viquad")
TASK_LANG: Dict[str, str] = {"hotpotqa": "en", "newsqa": "en", "vimqa": "vi", "viquad": "vi"}

_CAP_ENTITY_RE = re.compile(
    r"\b(?:[A-ZĐÀ-Ỹ][a-zà-ỹ0-9'-]+(?:\s+(?:of|the|in|on|at|for|and|de|van|von|al|[A-ZĐÀ-Ỹ][a-zà-ỹ0-9'-]+)){0,4})\b"
)
_NUM_ENTITY_RE = re.compile(r"\b\d{4}\b|\b\d+(?:[.,]\d+)?%?\b")
_SENT_RE = re.compile(r"(?<=[.!?])\s+")


def fast_extract_entities_and_edges(text: str, max_entities: int = 120) -> Tuple[list, list, list]:
    """Identical lightweight EN+VI entity/co-occurrence extractor used in benchmark_paper_vs_improved.py."""
    sents = [s.strip() for s in _SENT_RE.split(str(text or "")) if s.strip()]
    ent_counts: Counter[str] = Counter()
    ent_types: Dict[str, str] = {}
    sent_ents: List[List[str]] = []

    for s in sents:
        found: List[str] = []
        for m in _CAP_ENTITY_RE.finditer(s):
            nm = normalize_space(m.group(0))
            if len(nm) >= 2:
                ent_counts[nm] += 1
                ent_types.setdefault(nm, "ENT")
                if nm not in found:
                    found.append(nm)
        for m in _NUM_ENTITY_RE.finditer(s):
            nm = m.group(0)
            ent_counts[nm] += 1
            ent_types.setdefault(nm, "DATE" if (len(nm) == 4 and nm.isdigit() and 1000 <= int(nm) <= 2100) else "NUM")
            if nm not in found:
                found.append(nm)
        if found:
            sent_ents.append(found[:12])

    top_ents = [nm for nm, _ in ent_counts.most_common(max_entities)]
    top_set = set(top_ents)

    ents_raw: List[Dict[str, Any]] = [
        {"id": nm, "type": ent_types.get(nm, "ENT"), "mentions": int(ent_counts[nm])}
        for nm in top_ents
    ]
    inc_edges: List[Tuple[str, str, str]] = []
    triples: List[Tuple[str, str, str]] = []
    rel_seen: Dict[str, int] = {}

    for group in sent_ents:
        g = [nm for nm in group if nm in top_set][:8]
        for i in range(len(g)):
            for j in range(i + 1, min(i + 3, len(g))):
                a, b = g[i], g[j]
                rel_id = f"cooc:{i}_{j}"
                rel_seen[rel_id] = rel_seen.get(rel_id, 0) + 1
                inc_edges.append((a, rel_id, "inc:src"))
                inc_edges.append((rel_id, b, "inc:tgt"))
                triples.append((a, rel_id, b))

    for rel_id, cnt in rel_seen.items():
        ents_raw.append({"id": rel_id, "type": "REL", "rel": rel_id, "mentions": cnt})

    return ents_raw, inc_edges, triples


PAPER_MODELS: Dict[str, Dict[str, Any]] = {
    "mixtral_8x7b": {
        "hf": "TheBloke/Mixtral-8x7B-Instruct-v0.1-AWQ",
        "quantization": None,  # auto-detected from config.json (awq) on A100
        "dtype": "half",
        "max_model_len": 4096,
        "gpu_memory_utilization": 0.90,
        "enforce_eager": False,
        "no_system_role": True,
        # Verified L4 (24GB) fallback via Ollama (llama.cpp CUDA, 18.96 GiB Q3_K_M + Q4_0 KV cache)
        # Auto-falls back to verified Q2_K (14.57 GiB) if Q3_K_M cannot fit 100% on GPU
        "l4_gguf_repo": "TheBloke/Mixtral-8x7B-Instruct-v0.1-GGUF",
        "l4_gguf_file": "mixtral-8x7b-instruct-v0.1.Q3_K_M.gguf",
        "l4_gguf_fallback_file": "mixtral-8x7b-instruct-v0.1.Q2_K.gguf",
        "l4_tokenizer": "TheBloke/Mixtral-8x7B-Instruct-v0.1-AWQ",
        "l4_max_model_len": 3072,
        "l4_parallel": 2,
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
        "max_model_len": 4096,
        "gpu_memory_utilization": 0.90,
        "enforce_eager": False,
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
        "max_model_len": 4096,
        "gpu_memory_utilization": 0.90,
        "enforce_eager": False,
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
        "enforce_eager": True,  # required on L4 (sm_89) to avoid CUDA graph / MXFP4 MoE crash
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
    """Extract the final channel content if gpt-oss outputs Harmony channel tags."""
    if "<|channel|>final<|message|>" in text:
        text = text.split("<|channel|>final<|message|>")[-1]
    text = re.sub(r"<\|[^|]+\|>", "", text)
    return text.strip()


def render_prompt(tokenizer, msgs: List[Dict[str, str]], prefix: str, max_prompt_tokens: int, is_harmony: bool) -> str:
    extra_kw: Dict[str, Any] = {}
    if is_harmony:
        extra_kw["reasoning_effort"] = "low"
    try:
        text = tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, date_string="26 Jul 2024", **extra_kw
        )
    except TypeError:
        try:
            text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **extra_kw)
        except TypeError:
            text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    # For Harmony reasoning models (gpt-oss-20b), do not append raw JSON prefix before channel header
    if not is_harmony and prefix:
        text = text + prefix

    ids = tokenizer.encode(text, add_special_tokens=False)
    if len(ids) > max_prompt_tokens:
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
    max_prompt = int(cfg["max_model_len"]) - max_new - 64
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
    max_prompt = int(cfg["max_model_len"]) - max_new - 64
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


# ==============================================================================
# Backend A: Ollama (llama.cpp CUDA) for Mixtral-8x7B Q3_K_M on L4 (24GB VRAM)
# ==============================================================================
def _ollama_alive(base_url: str = "http://127.0.0.1:11434") -> bool:
    try:
        with urllib.request.urlopen(f"{base_url}/api/tags", timeout=3) as r:
            return r.status == 200
    except Exception:
        return False


def _restart_ollama_server(parallel: int, kv_type: str = "q4_0") -> None:
    subprocess.run(["pkill", "-f", "ollama serve"], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(1.5)
    env = os.environ.copy()
    env["OLLAMA_FLASH_ATTENTION"] = "1"
    env["OLLAMA_KV_CACHE_TYPE"] = kv_type
    env["OLLAMA_NUM_PARALLEL"] = str(parallel)
    env["OLLAMA_MAX_LOADED_MODELS"] = "1"
    env["OLLAMA_KEEP_ALIVE"] = "60m"
    log_f = open("/tmp/ollama_serve.log", "w", encoding="utf-8")
    subprocess.Popen(["ollama", "serve"], env=env, stdout=log_f, stderr=subprocess.STDOUT)
    for _ in range(30):
        if _ollama_alive():
            break
        time.sleep(1.0)
    if not _ollama_alive():
        raise RuntimeError("Failed to start `ollama serve`. Check /tmp/ollama_serve.log")
    print(f"[Ollama] Server started (FlashAttention=1, KV={kv_type}, parallel={parallel})", flush=True)


def _ensure_ollama_model(cfg: Dict[str, Any], model_tag: str = "mixtral-l4") -> Tuple[str, Any, int, int]:
    """
    Guarantees Mixtral-8x7B loads cleanly on L4 (22.49 GiB):
      Tier 1: Q3_K_M (18.96 GiB) + q4_0 KV cache + parallel=2 + num_ctx=3072 (~20.7 GiB total, 100% GPU)
      Tier 2: Q2_K   (14.57 GiB) + q8_0 KV cache + parallel=4 + num_ctx=4096 (~17.0 GiB total, 100% GPU)
    Returns: (model_tag, tokenizer, active_num_ctx, active_parallel)
    """
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer

    if not shutil.which("ollama"):
        raise RuntimeError("Ollama is not installed. Run `curl -fsSL https://ollama.com/install.sh | sh` first.")

    tokenizer = AutoTokenizer.from_pretrained(cfg["l4_tokenizer"])
    tiers = [
        (cfg["l4_gguf_file"], int(cfg.get("l4_max_model_len", 3072)), int(cfg.get("l4_parallel", 2)), "q4_0"),
    ]
    if cfg.get("l4_gguf_fallback_file"):
        tiers.append((cfg["l4_gguf_fallback_file"], 4096, 4, "q8_0"))

    last_err = None
    for tier_idx, (gguf_file, num_ctx, parallel, kv_type) in enumerate(tiers, 1):
        print(f"\n[Ollama Tier {tier_idx}] Trying {gguf_file} (num_ctx={num_ctx}, parallel={parallel}, kv={kv_type}) ...", flush=True)
        _restart_ollama_server(parallel=parallel, kv_type=kv_type)

        gguf_path = os.path.realpath(hf_hub_download(repo_id=cfg["l4_gguf_repo"], filename=gguf_file))
        print(f"[Download] Ready: {gguf_path} ({os.path.getsize(gguf_path) / (1024**3):.2f} GiB)", flush=True)

        with tempfile.NamedTemporaryFile("w", suffix=".Modelfile", delete=False, encoding="utf-8") as mf:
            mf.write(f"FROM {gguf_path}\nPARAMETER num_ctx {num_ctx}\n")
            mf_path = mf.name
        try:
            subprocess.run(["ollama", "create", model_tag, "-f", mf_path], check=True)
        finally:
            os.unlink(mf_path)

        try:
            t_warm = time.time()
            test_res = _ollama_generate_one(
                model_tag,
                '<s>[INST] Answer in JSON: What is 2+2? [/INST]{"answer": "',
                max_tokens=16,
                temperature=0.0,
                stops=list(KIND_CFG["direct"]["stop"]),
                num_ctx=num_ctx,
            )
            print(f"[Ollama Tier {tier_idx} Smoke Test OK] loaded in {time.time() - t_warm:.1f}s -> sample reply={test_res['text']!r}", flush=True)
            return model_tag, tokenizer, num_ctx, parallel
        except Exception as e:
            last_err = e
            print(f"[Ollama Tier {tier_idx} FAILED] {e}", flush=True)
            subprocess.run(["ollama", "rm", model_tag], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    raise RuntimeError(f"All Ollama L4 tiers failed. Last error: {last_err}")


def _ollama_generate_one(
    model_tag: str,
    prompt: str,
    max_tokens: int,
    temperature: float,
    stops: Optional[List[str]],
    num_ctx: int,
    base_url: str = "http://127.0.0.1:11434",
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "model": model_tag,
        "prompt": prompt,
        "raw": True,
        "stream": False,
        "options": {
            "temperature": float(temperature),
            "num_predict": int(max_tokens),
            "num_ctx": int(num_ctx),
        },
    }
    if stops:
        payload["options"]["stop"] = list(stops)
    data = json.dumps(payload).encode("utf-8")

    last_err = None
    for attempt in range(3):
        try:
            req = urllib.request.Request(
                f"{base_url}/api/generate",
                data=data,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=180) as resp:
                out = json.loads(resp.read().decode("utf-8"))
            txt = str(out.get("response", ""))
            done_reason = str(out.get("done_reason", "stop"))
            # Detect whether a stop string was matched (done_reason == 'stop' and didn't hit length)
            stop_reason = (stops[0] if (stops and done_reason == "stop") else None)
            return {
                "text": txt,
                "stop_reason": stop_reason,
                "finish_reason": "length" if done_reason == "length" else "stop",
                "tokens_in": int(out.get("prompt_eval_count", 0) or 0),
                "tokens_out": int(out.get("eval_count", 0) or 0),
            }
        except urllib.error.HTTPError as e:
            body = ""
            try:
                body = e.read().decode("utf-8", errors="ignore")
            except Exception:
                pass
            last_err = f"{e} | body={body[:400]}"
            time.sleep(1.5 * (attempt + 1))
        except Exception as e:
            last_err = e
            time.sleep(1.5 * (attempt + 1))
    tail_log = ""
    if os.path.exists("/tmp/ollama_serve.log"):
        tail_log = "\n--- /tmp/ollama_serve.log (tail) ---\n" + open("/tmp/ollama_serve.log", encoding="utf-8", errors="ignore").read()[-1500:]
    raise RuntimeError(f"Ollama request failed after 3 retries: {last_err}{tail_log}")


def _ollama_generate_batch(
    model_tag: str,
    prompts: List[str],
    max_tokens: int,
    temperature: float,
    stops: Optional[List[str]],
    num_ctx: int,
    parallel: int = 4,
) -> List[Dict[str, Any]]:
    n = len(prompts)
    results: List[Optional[Dict[str, Any]]] = [None] * n
    t0 = time.time()
    done = 0

    def _worker(idx: int) -> Tuple[int, Dict[str, Any]]:
        res = _ollama_generate_one(model_tag, prompts[idx], max_tokens, temperature, stops, num_ctx)
        return idx, res

    with ThreadPoolExecutor(max_workers=parallel) as pool:
        for idx, res in pool.map(_worker, range(n)):
            results[idx] = res
            done += 1
            if done % 200 == 0 or done == n:
                elapsed = max(time.time() - t0, 1e-6)
                rate = done / elapsed
                eta_min = (n - done) / max(rate, 1e-6) / 60.0
                print(f"  [Ollama] {done}/{n} ({100.0 * done / n:.1f}%) | {rate:.2f} req/s | ETA {eta_min:.1f}m", flush=True)
    return [r for r in results if r is not None]


# ==============================================================================
# Unified runner (auto-picks Ollama for Mixtral on L4, vLLM for everything else)
# ==============================================================================
def run_single_model(llm_key: str, tasks: List[str], phases: List[str], out_root: Path, dry_run: bool = False) -> None:
    cfg = dict(PAPER_MODELS[llm_key])
    roles = load_roles()
    is_harmony = bool(cfg.get("harmony", False))

    if dry_run:
        from transformers import AutoTokenizer

        tok_id = cfg["hf"]
        print(f"[DRY-RUN] Checking tokenizer & prompt building for {llm_key} ({tok_id}) ...")
        tokenizer = AutoTokenizer.from_pretrained(tok_id)
        for task in tasks:
            q_df = pd.read_parquet(REPO / "data" / "questions" / "validation" / task / "questions.parquet").head(2)
            for ph in phases:
                if ph == "links":
                    ps, ms = build_link_prompts(q_df, task, llm_key, cfg, tokenizer)
                else:
                    ps, ms = build_answer_prompts(q_df, task, llm_key, cfg, roles, tokenizer)
                max_len = max(len(tokenizer.encode(p, add_special_tokens=False)) for p in ps)
                print(f"  [OK] {llm_key} | {task:8s} | {ph:7s} -> {len(ps)} prompts, max_tokens={max_len}")
        return

    import torch

    vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)) if torch.cuda.is_available() else 0.0
    use_l4_ollama = bool(cfg.get("l4_gguf_repo")) and (0.0 < vram_gb < 32.0)
    if use_l4_ollama:
        cfg["max_model_len"] = int(cfg["l4_max_model_len"])
        print(f"[Auto-L4 Mode] Detected {vram_gb:.1f} GiB VRAM -> using Ollama CUDA + {cfg['l4_gguf_file']} (18.96 GiB)", flush=True)

    # Check already-completed shards before loading any model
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

    engine = None
    ollama_tag = None
    if use_l4_ollama:
        ollama_tag, tokenizer, active_ctx, active_par = _ensure_ollama_model(cfg)
        cfg["max_model_len"] = active_ctx
        cfg["l4_parallel"] = active_par
    else:
        from vllm import LLM

        print(f"\n================ LOADING {llm_key} ({cfg['hf']}) via vLLM ================", flush=True)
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
            temp = 0.0
        else:
            prompts, meta_rows = build_answer_prompts(q_df, task, llm_key, cfg, roles, tokenizer)
            max_toks = 256 if is_harmony else int(KIND_CFG["direct"]["max_tokens"][lang])
            stops = None if is_harmony else list(KIND_CFG["direct"]["stop"])
            temp = 0.3

        if use_l4_ollama:
            raw_outs = _ollama_generate_batch(
                ollama_tag, prompts, max_tokens=max_toks, temperature=temp, stops=stops,
                num_ctx=int(cfg["max_model_len"]), parallel=int(cfg.get("l4_parallel", 4)),
            )
        else:
            from vllm import SamplingParams

            sp = SamplingParams(temperature=temp, max_tokens=max_toks, stop=stops)
            v_outs = engine.generate(prompts, sp)
            raw_outs = []
            for out in v_outs:
                cand = out.outputs[0]
                raw_outs.append(
                    {
                        "text": cand.text,
                        "stop_reason": cand.stop_reason,
                        "finish_reason": cand.finish_reason,
                        "tokens_in": int(len(out.prompt_token_ids)),
                        "tokens_out": int(len(cand.token_ids)),
                    }
                )

        records = []
        if ph == "links":
            for (qid, aid), r in zip(meta_rows, raw_outs):
                raw_txt = _strip_harmony(r["text"]) if is_harmony else finish_reply("links", r["text"], r["stop_reason"])
                records.append(
                    {
                        "qid": qid,
                        "llm": llm_key,
                        "prompt": aid,
                        "selection": raw_txt,
                        "tokens_in": r["tokens_in"],
                        "tokens_out": r["tokens_out"],
                        "cut_off": bool(r["finish_reason"] == "length"),
                        "run_id": f"colab_{llm_key}",
                    }
                )
        else:
            for (qid, sid), r in zip(meta_rows, raw_outs):
                full_reply = _strip_harmony(r["text"]) if is_harmony else finish_reply("direct", r["text"], r["stop_reason"])
                ans = parse_answer(full_reply, lang)
                if ans == "No answer" and is_harmony and full_reply:
                    ans = OpenAILLM._limit_words(full_reply.splitlines()[-1].strip().strip('"'), 25) or "No answer"
                records.append(
                    {
                        "qid": qid,
                        "llm": llm_key,
                        "prompt": sid,
                        "answer": ans,
                        "reasoning": "",
                        "tokens_in": r["tokens_in"],
                        "tokens_out": r["tokens_out"],
                        "cut_off": bool(r["finish_reason"] == "length"),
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
    ap = argparse.ArgumentParser(description="Colab Pro runner for 4 AgentRouter paper models.")
    ap.add_argument("--model", choices=list(PAPER_MODELS.keys()), help="Single model key to run in this process")
    ap.add_argument("--phases", default="links,answers", help="Comma-separated: links,answers")
    ap.add_argument("--tasks", default="hotpotqa,newsqa,vimqa,viquad")
    ap.add_argument("--out-root", default=str(REPO / "data" / "llm_answers" / "paper_models" / "validation"))
    ap.add_argument("--merge", action="store_true", help="Merge all 4 models' shards into final parquet files")
    ap.add_argument("--dry-run", action="store_true", help="Validate tokenizers & prompt templates without GPU weights")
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
    run_single_model(args.model, tasks, phases, out_root, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
