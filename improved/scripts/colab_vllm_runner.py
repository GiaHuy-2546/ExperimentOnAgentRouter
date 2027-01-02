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
import math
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
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
        # Verified official Ollama registry tags for L4 (22.49 GiB) — modern stacked MoE GGUF format
        # Tier 1: mixtral:8x7b-instruct-v0.1-q3_K_S (19.03 GiB) + q4_0 KV cache
        # Tier 2: mixtral:8x7b-instruct-v0.1-q2_K   (16.12 GiB) + q8_0 KV cache
        "l4_ollama_tag": "mixtral:8x7b-instruct-v0.1-q3_K_S",
        "l4_ollama_fallback_tag": "mixtral:8x7b-instruct-v0.1-q2_K",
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


# How many prompts were longer than the model limit and lost their middle part.
PROMPTS_CUT = [0]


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
        PROMPTS_CUT[0] += 1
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


def _extract_logprob_stats(token_ids: Sequence[int], tok_logprobs: Any) -> Dict[str, float]:
    """Extract compact confidence metrics from vLLM per-token top-k logprobs."""
    nan = float("nan")
    if not tok_logprobs:
        return {"mean_logprob": nan, "min_logprob": nan, "sum_logprob": nan, "mean_margin": nan, "mean_entropy": nan}
    chosen_lps: List[float] = []
    margins: List[float] = []
    entropies: List[float] = []
    for idx, lp_dict in enumerate(tok_logprobs):
        if not lp_dict:
            continue
        vals: List[float] = []
        chosen_val: Optional[float] = None
        tid = token_ids[idx] if idx < len(token_ids) else None
        for k_id, obj in lp_dict.items():
            v = float(getattr(obj, "logprob", obj))
            vals.append(v)
            if tid is not None and int(k_id) == int(tid):
                chosen_val = v
        if not vals:
            continue
        vals.sort(reverse=True)
        if chosen_val is None:
            chosen_val = vals[0]
        chosen_lps.append(chosen_val)
        if len(vals) >= 2:
            margins.append(vals[0] - vals[1])
        ps = [math.exp(max(v, -50.0)) for v in vals]
        ent = -sum(p * math.log(max(p, 1e-12)) for p in ps if p > 0.0)
        entropies.append(ent)
    if not chosen_lps:
        return {"mean_logprob": nan, "min_logprob": nan, "sum_logprob": nan, "mean_margin": nan, "mean_entropy": nan}
    return {
        "mean_logprob": round(sum(chosen_lps) / len(chosen_lps), 5),
        "min_logprob": round(min(chosen_lps), 5),
        "sum_logprob": round(sum(chosen_lps), 5),
        "mean_margin": round(sum(margins) / len(margins), 5) if margins else 0.0,
        "mean_entropy": round(sum(entropies) / len(entropies), 5) if entropies else 0.0,
    }


def build_answer_prompts(
    df: pd.DataFrame,
    task: str,
    llm_key: str,
    cfg: Dict[str, Any],
    roles: Dict[str, Dict[str, Dict[str, Any]]],
    tokenizer,
    selected_prompts: Optional[Sequence[str]] = None,
) -> Tuple[List[str], List[Tuple[str, str]]]:
    lang = TASK_LANG[task]
    is_harmony = bool(cfg.get("harmony", False))
    no_system = bool(cfg.get("no_system_role", False))
    max_new = 256 if is_harmony else int(KIND_CFG["direct"]["max_tokens"][lang])
    max_prompt = int(cfg["max_model_len"]) - max_new - 64
    prefix = "" if is_harmony else str(KIND_CFG["direct"]["prefix"])
    use_prompts = list(selected_prompts) if selected_prompts else list(SETTINGS)

    prompts: List[str] = []
    meta_rows: List[Tuple[str, str]] = []

    for row in df.itertuples(index=False):
        qid = str(row.qid)
        question = str(row.question or "")
        reading = str(getattr(row, "reading", "") or getattr(row, "context", "") or "")

        for sid in use_prompts:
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


def _ensure_ollama_model(cfg: Dict[str, Any]) -> Tuple[str, Any, int, int]:
    """
    Pulls official Ollama registry Mixtral-8x7B (modern stacked MoE GGUF format) for L4 (22.49 GiB):
      Tier 1: mixtral:8x7b-instruct-v0.1-q3_K_S (19.03 GiB) + q4_0 KV cache + parallel=2 + num_ctx=3072
      Tier 2: mixtral:8x7b-instruct-v0.1-q2_K   (16.12 GiB) + q8_0 KV cache + parallel=4 + num_ctx=4096
    Returns: (model_tag, tokenizer, active_num_ctx, active_parallel)
    """
    from transformers import AutoTokenizer

    if not shutil.which("ollama"):
        raise RuntimeError("Ollama is not installed. Run `curl -fsSL https://ollama.com/install.sh | sh` first.")

    tokenizer = AutoTokenizer.from_pretrained(cfg["l4_tokenizer"])
    tiers = [
        (cfg["l4_ollama_tag"], int(cfg.get("l4_max_model_len", 3072)), int(cfg.get("l4_parallel", 2)), "q4_0"),
    ]
    if cfg.get("l4_ollama_fallback_tag"):
        tiers.append((cfg["l4_ollama_fallback_tag"], 4096, 4, "q8_0"))

    last_err = None
    for tier_idx, (model_tag, num_ctx, parallel, kv_type) in enumerate(tiers, 1):
        print(f"\n[Ollama Tier {tier_idx}] Pulling official {model_tag} (num_ctx={num_ctx}, parallel={parallel}, kv={kv_type}) ...", flush=True)
        _restart_ollama_server(parallel=parallel, kv_type=kv_type)
        subprocess.run(["ollama", "pull", model_tag], check=True)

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
def run_single_model(
    llm_key: str,
    tasks: List[str],
    phases: List[str],
    out_root: Path,
    dry_run: bool = False,
    split: str = "validation",
    selected_prompts: Optional[Sequence[str]] = None,
    logprobs: int = 0,
    readings: Optional[Sequence[str]] = None,
    task_prompts: Optional[Dict[str, List[str]]] = None,
    max_model_len: int = 0,
    limit: int = 0,
) -> None:
    """
    `readings` (e.g. cut, full, tfidf_inq) replaces the saved reading of every question by one built from its full passage,
    and writes to `<out_root>/<reading>/<task>/parts`. None keeps the saved reading. With `readings`, a prompt that does
    not fit the model stops the run instead of losing its middle part.
    """
    cfg = dict(PAPER_MODELS[llm_key])
    if max_model_len:
        cfg["max_model_len"] = int(max_model_len)
    task_prompts = task_prompts or {}
    roles = load_roles()
    is_harmony = bool(cfg.get("harmony", False))
    use_prompts = list(selected_prompts) if selected_prompts else list(SETTINGS)
    default_prompts = use_prompts
    for pr in use_prompts + [p for ps in task_prompts.values() for p in ps]:
        if pr not in SETTINGS:
            raise ValueError(f"Unknown prompt {pr!r}; expected subset of {SETTINGS}")

    if dry_run:
        from transformers import AutoTokenizer

        tok_id = cfg["hf"]
        print(f"[DRY-RUN] Checking tokenizer & prompt building for {llm_key} ({tok_id}), split={split}, prompts={use_prompts}, logprobs={logprobs} ...")
        tokenizer = AutoTokenizer.from_pretrained(tok_id)
        for task in tasks:
            q_df = pd.read_parquet(REPO / "data" / "questions" / split / task / "questions.parquet").head(2)
            for ph in phases:
                if ph == "links":
                    ps, ms = build_link_prompts(q_df, task, llm_key, cfg, tokenizer)
                else:
                    ps, ms = build_answer_prompts(q_df, task, llm_key, cfg, roles, tokenizer, selected_prompts=use_prompts)
                max_len = max(len(tokenizer.encode(p, add_special_tokens=False)) for p in ps)
                print(f"  [OK] {llm_key} | {split}/{task:8s} | {ph:7s} -> {len(ps)} prompts, max_tokens={max_len}")
        return

    import torch

    vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)) if torch.cuda.is_available() else 0.0
    use_l4_ollama = bool(cfg.get("l4_ollama_tag")) and (0.0 < vram_gb < 32.0)
    if use_l4_ollama:
        cfg["max_model_len"] = int(cfg["l4_max_model_len"])
        print(f"[Auto-L4 Mode] Detected {vram_gb:.1f} GiB VRAM -> using official Ollama {cfg['l4_ollama_tag']}", flush=True)

    # Check already-completed shards before loading any model
    todo = []
    for reading, task in [(r, t) for r in (readings or [None]) for t in tasks]:
        q_df = pd.read_parquet(REPO / "data" / "questions" / split / task / "questions.parquet")
        if limit:
            q_df = q_df.iloc[longest_and_first(q_df["context"], limit)].reset_index(drop=True)
        if reading:
            q_df = with_reading(q_df, task, reading)
        use_prompts = task_prompts.get(task) or default_prompts
        parts_dir = (out_root / reading if reading else out_root) / task / "parts"
        parts_dir.mkdir(parents=True, exist_ok=True)
        for ph in phases:
            expected_rows = len(q_df) * (len(SETTINGS) if ph == "links" else len(use_prompts))
            fname = f"kg_links_{llm_key}.parquet" if ph == "links" else f"agent_answers_{llm_key}.parquet"
            fpath = parts_dir / fname
            if fpath.exists():
                try:
                    existing = pd.read_parquet(fpath, columns=["qid", "prompt"])
                    n_have = len(existing)
                    have_prompts = set(existing["prompt"].astype(str).unique().tolist())
                    prompts_ok = (ph == "links") or set(use_prompts).issubset(have_prompts)
                    if n_have >= expected_rows and prompts_ok:
                        print(f"[SKIP] {llm_key} | {split}/{task} | {ph} already complete ({n_have}/{expected_rows} rows)")
                        continue
                except Exception:
                    pass
            todo.append((task, ph, fpath, q_df, use_prompts, reading))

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

    for task, ph, fpath, q_df, use_prompts, reading in todo:
        lang = TASK_LANG[task]
        PROMPTS_CUT[0] = 0
        t0 = time.time()
        print(f"\n[RUN] {llm_key} | {split}/{task} ({len(q_df)} qs) | phase={ph} | prompts={use_prompts if ph == 'answers' else SETTINGS} | logprobs={logprobs} ...", flush=True)

        if ph == "links":
            prompts, meta_rows = build_link_prompts(q_df, task, llm_key, cfg, tokenizer)
            max_toks = 384 if is_harmony else int(KIND_CFG["links"]["max_tokens"][lang])
            stops = None if is_harmony else list(KIND_CFG["links"]["stop"])
            temp = 0.0
        else:
            prompts, meta_rows = build_answer_prompts(q_df, task, llm_key, cfg, roles, tokenizer, selected_prompts=use_prompts)
            max_toks = 256 if is_harmony else int(KIND_CFG["direct"]["max_tokens"][lang])
            stops = None if is_harmony else list(KIND_CFG["direct"]["stop"])
            temp = 0.3

        if reading:
            print(f"      reading={reading} | prompts longer than the model limit: {PROMPTS_CUT[0]}", flush=True)
            if PROMPTS_CUT[0]:
                raise SystemExit(f"{task}/{reading}: {PROMPTS_CUT[0]} prompts do not fit {cfg['max_model_len']} tokens. Raise --max-model-len.")

        if use_l4_ollama:
            raw_outs = _ollama_generate_batch(
                ollama_tag, prompts, max_tokens=max_toks, temperature=temp, stops=stops,
                num_ctx=int(cfg["max_model_len"]), parallel=int(cfg.get("l4_parallel", 4)),
            )
        else:
            from vllm import SamplingParams

            sp_kwargs: Dict[str, Any] = {"temperature": temp, "max_tokens": max_toks, "stop": stops}
            if ph == "answers" and logprobs > 0:
                sp_kwargs["logprobs"] = int(logprobs)
            sp = SamplingParams(**sp_kwargs)
            v_outs = engine.generate(prompts, sp)
            raw_outs = []
            for out in v_outs:
                cand = out.outputs[0]
                rec_out: Dict[str, Any] = {
                    "text": cand.text,
                    "stop_reason": cand.stop_reason,
                    "finish_reason": cand.finish_reason,
                    "tokens_in": int(len(out.prompt_token_ids)),
                    "tokens_out": int(len(cand.token_ids)),
                }
                if ph == "answers" and logprobs > 0:
                    rec_out.update(_extract_logprob_stats(cand.token_ids, getattr(cand, "logprobs", None)))
                raw_outs.append(rec_out)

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
                rec = {
                    "qid": qid,
                    "llm": llm_key,
                    "prompt": sid,
                    "answer": ans,
                    "reasoning": "",
                    "tokens_in": r["tokens_in"],
                    "tokens_out": r["tokens_out"],
                    "cut_off": bool(r["finish_reason"] == "length"),
                    "run_id": f"colab_{llm_key}_{split}",
                }
                if reading:
                    rec["reading"] = reading
                if logprobs > 0:
                    for k_lp in ("mean_logprob", "min_logprob", "sum_logprob", "mean_margin", "mean_entropy"):
                        rec[k_lp] = r.get(k_lp, float("nan"))
                records.append(rec)

        pd.DataFrame(records).to_parquet(fpath, index=False)
        print(f"[SAVED] {fpath} ({len(records)} rows) in {time.time() - t0:.1f}s", flush=True)


def longest_and_first(texts, limit: int) -> List[int]:
    """Rows of a small test: half of them the longest passages (these can overflow the model), the rest from the top."""
    by_len = sorted(range(len(texts)), key=lambda i: -len(texts.iloc[i]))[: max(1, limit // 2)]
    rest = [i for i in range(len(texts)) if i not in set(by_len)][: max(0, limit - len(by_len))]
    return sorted(by_len + rest)


def with_reading(q_df: pd.DataFrame, task: str, reading: str) -> pd.DataFrame:
    """Same length limit as the saved KG reading of this dataset. `full` is the whole passage, never shortened."""
    from agentrouter_train.evidence import build_views, split_paragraphs
    from run_upgrade import TASKS as READING_TASKS

    budget = int(READING_TASKS[task]["budget"])
    if reading == "full":
        text = ["\n\n".join(split_paragraphs(c)[1]) for c in q_df["context"]]
    else:
        text = [build_views(q, c, budget, [reading])[reading] for q, c in zip(q_df["question"], q_df["context"])]
    return q_df.assign(reading=text)


def merge_shards(
    tasks: List[str],
    out_root: Path,
    models: Optional[Sequence[str]] = None,
    phases: Optional[Sequence[str]] = None,
    split: str = "validation",
    selected_prompts: Optional[Sequence[str]] = None,
) -> None:
    expected_llms = list(models) if models else list(PAPER_MODELS.keys())
    merge_phases = set(phases) if phases else {"links", "answers"}
    use_prompts = list(selected_prompts) if selected_prompts else None
    grand_total = 0

    for task in tasks:
        tdir = out_root / task
        pdir = tdir / "parts"
        ans_dfs, link_dfs = [], []
        missing = []
        for llm_key in expected_llms:
            if "answers" in merge_phases:
                ap = pdir / f"agent_answers_{llm_key}.parquet"
                if ap.exists():
                    df_a = pd.read_parquet(ap)
                    if use_prompts is not None:
                        df_a = df_a[df_a["prompt"].astype(str).isin(use_prompts)].copy()
                    ans_dfs.append(df_a)
                else:
                    missing.append(str(ap))
            if "links" in merge_phases:
                lp = pdir / f"kg_links_{llm_key}.parquet"
                if lp.exists():
                    link_dfs.append(pd.read_parquet(lp))
                else:
                    missing.append(str(lp))

        if missing:
            raise FileNotFoundError(f"[{task}] Missing shards before merge:\n  " + "\n  ".join(missing))

        msg_parts = []
        if ans_dfs:
            merged_ans = (
                pd.concat(ans_dfs, ignore_index=True)
                .drop_duplicates(subset=["qid", "llm", "prompt"], keep="last")
                .sort_values(["qid", "llm", "prompt"])
                .reset_index(drop=True)
            )
            merged_ans.to_parquet(tdir / "agent_answers.parquet", index=False)
            n_q = merged_ans["qid"].nunique()
            n_m = merged_ans["llm"].nunique()
            n_p = merged_ans["prompt"].nunique()
            lp_ok = int(merged_ans["mean_logprob"].notna().sum()) if "mean_logprob" in merged_ans.columns else 0
            cut_n = int(merged_ans["cut_off"].sum()) if "cut_off" in merged_ans.columns else 0
            grand_total += len(merged_ans)
            msg_parts.append(f"answers={len(merged_ans)} ({n_q}q x {n_m}m x {n_p}p, cut_off={cut_n}, logprobs={lp_ok})")
            # Integrity check against questions.parquet ONLY (NEVER reads gold.parquet!)
            q_path = REPO / "data" / "questions" / split / task / "questions.parquet"
            if q_path.exists():
                expected_q = len(pd.read_parquet(q_path, columns=["qid"]))
                expected_rows = expected_q * len(expected_llms) * (len(use_prompts) if use_prompts else n_p)
                if len(merged_ans) != expected_rows:
                    raise RuntimeError(f"[{task}] Row mismatch: got {len(merged_ans)}, expected {expected_rows} ({expected_q}q)")

        if link_dfs:
            merged_links = (
                pd.concat(link_dfs, ignore_index=True)
                .drop_duplicates(subset=["qid", "llm", "prompt"], keep="last")
                .sort_values(["qid", "llm", "prompt"])
                .reset_index(drop=True)
            )
            merged_links.to_parquet(tdir / "kg_links.parquet", index=False)
            msg_parts.append(f"kg_links={len(merged_links)}")

        if split == "validation":
            src_folds = REPO / "data" / "llm_answers" / "validation" / task / "folds.csv"
            if src_folds.exists():
                shutil.copy2(src_folds, tdir / "folds.csv")

        print(f"[MERGED] {split}/{task}: " + ", ".join(msg_parts), flush=True)
    if grand_total:
        print(f"[AUDIT OK — NO GOLD TOUCHED] Total merged answer rows across {len(tasks)} tasks: {grand_total:,}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Colab Pro runner for AgentRouter paper models (full or B-Lite).")
    ap.add_argument("--model", choices=list(PAPER_MODELS.keys()), help="Single model key to run in this process")
    ap.add_argument("--split", choices=("validation", "test"), default="validation")
    ap.add_argument("--phases", default="links,answers", help="Comma-separated: links,answers")
    ap.add_argument("--prompts", default=",".join(SETTINGS), help="Comma-separated prompt subset for answers phase")
    ap.add_argument("--logprobs", type=int, default=0, help="Top-k token logprobs to record during answers phase (e.g. 5)")
    ap.add_argument("--tasks", default="hotpotqa,newsqa,vimqa,viquad")
    ap.add_argument("--out-root", default="", help="Output root (defaults to data/llm_answers/paper_models/<split>)")
    ap.add_argument("--merge", action="store_true", help="Merge model shards into final parquet files")
    ap.add_argument("--merge-models", default=",".join(PAPER_MODELS.keys()), help="Comma-separated models to merge")
    ap.add_argument("--readings", default="", help="Comma-separated readings built from the full passage: cut,full,tfidf_inq,graph")
    ap.add_argument("--task-prompts", default="", help="Prompts per dataset, e.g. hotpotqa=cot,vimqa=react_reflect")
    ap.add_argument("--max-model-len", type=int, default=0, help="Overrides the model's context limit in tokens")
    ap.add_argument("--limit", type=int, default=0, help="Small test: this many questions per dataset, half of them the longest")
    ap.add_argument("--dry-run", action="store_true", help="Validate tokenizers & prompt templates without GPU weights")
    args = ap.parse_args()

    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    phases = [p.strip() for p in args.phases.split(",") if p.strip()]
    selected_prompts = [p.strip() for p in args.prompts.split(",") if p.strip()]
    out_root = Path(args.out_root) if args.out_root else (REPO / "data" / "llm_answers" / "paper_models" / args.split)
    out_root.mkdir(parents=True, exist_ok=True)

    if args.merge:
        merge_models = [m.strip() for m in args.merge_models.split(",") if m.strip()]
        merge_shards(tasks, out_root, models=merge_models, phases=phases, split=args.split, selected_prompts=selected_prompts)
        return

    if not args.model:
        ap.error("Specify --model <key> or --merge")

    run_single_model(
        args.model,
        tasks,
        phases,
        out_root,
        dry_run=args.dry_run,
        split=args.split,
        selected_prompts=selected_prompts,
        logprobs=int(args.logprobs),
        readings=[r.strip() for r in args.readings.split(",") if r.strip()] or None,
        task_prompts={k: v.split("+") for k, v in (x.split("=") for x in args.task_prompts.split(",") if x.strip())},
        max_model_len=args.max_model_len,
        limit=args.limit,
    )


if __name__ == "__main__":
    main()
