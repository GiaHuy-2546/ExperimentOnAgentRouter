# -*- coding: utf-8 -*-
"""
Precompute agent answers cache (`agent_answers_cache.jsonl`) for one backbone at a time
(or all backbones), compatible with `AgentTrainer.py` and local vLLM / OpenAI-compatible servers.
"""
import sys
import os
import json
import time
import asyncio
import hashlib
import argparse
from typing import Dict, Any, List

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from tqdm import tqdm
from agentrouter_train import OpenAILLM, load_pyg, find_json_by_question, read_json, truncate, subgraph_blocks


def qid_md5(question_text: str) -> str:
    return hashlib.md5(question_text.encode("utf-8")).hexdigest()[:12]


def load_cache(cache_path: str) -> Dict[str, str]:
    seen: Dict[str, str] = {}
    if os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                    seen[f"{rec['qid_md5']}::{rec['agent_id']}"] = str(rec.get("answer", ""))
                except Exception:
                    continue
    return seen


def _is_bad_answer(ans: str) -> bool:
    return (ans or "").strip().lower() in {"", "no answer", "unanswerable"}


def parse_args():
    p = argparse.ArgumentParser(description="Precompute agent_answers_cache.jsonl by backbone")
    p.add_argument("--pt_path", type=str, required=True, help="Path to *_pyg.pt")
    p.add_argument("--json_dir", type=str, required=True, help="Path to *_json directory")
    p.add_argument("--out_dir", type=str, required=True, help="Output directory containing agent_answers_cache.jsonl")
    p.add_argument("--agents_cfg", type=str, default="prompts/roles.json")
    p.add_argument("--backbone", type=str, default="", help="Filter by backbone name (e.g. qwen2p5_3b). Empty = all.")
    p.add_argument("--llm_model", type=str, default="", help="Override served model name (optional)")
    p.add_argument("--llm_temp", type=float, default=0.3)
    p.add_argument("--llm_max_tokens", type=int, default=256)
    p.add_argument("--concurrency", type=int, default=16)
    p.add_argument("--chunk_samples", type=int, default=32,
                   help="Batch jobs across N samples at once to saturate DP=2 / micro-batching")
    p.add_argument("--retry_bad", action="store_true", help="Re-query cached entries whose answer is empty or 'No answer'")
    p.add_argument("--lang", type=str, choices=["en", "vi"], default="en", help="Prompt language")
    p.add_argument("--max_context_chars", type=int, default=3500, help="Context truncation limit in chars")
    p.add_argument("--max_answer_words", type=int, default=20, help="Max words in extracted answer")
    return p.parse_args()


async def main_async(args):
    os.makedirs(args.out_dir, exist_ok=True)
    cache_path = os.path.join(args.out_dir, "agent_answers_cache.jsonl")
    seen_keys = load_cache(cache_path)
    print(f"[Cache] Loaded {len(seen_keys)} existing entries from {cache_path}")

    with open(args.agents_cfg, "r", encoding="utf-8") as f:
        arr = json.load(f)
    agents_override: Dict[str, Dict[str, str]] = {}
    for a in arr:
        aid = a.get("id", "")
        if aid:
            agents_override[aid] = {
                "role": a.get("role", aid),
                "prompt": a.get("prompt", ""),
                "backbone_id": a.get("backbone_id", ""),
                "model": args.llm_model.strip() or a.get("model", ""),
            }

    llm = OpenAILLM(
        model=args.llm_model.strip() or "Qwen/Qwen2.5-3B-Instruct",
        temperature=args.llm_temp,
        max_tokens=args.llm_max_tokens,
        log_dir=os.path.join(args.out_dir, "llm_logs"),
        max_workers=args.concurrency,
        lang=args.lang,
    )
    if not llm.available():
        raise RuntimeError("LLM client not available. Set OPENAI_BASE_URL (for vLLM), TOGETHER_API_KEY, or OPENAI_API_KEY.")
    llm.set_agents(agents_override)

    graphs = load_pyg(args.pt_path)
    bb_filter = args.backbone.strip().lower()
    chunk_samples = max(1, int(args.chunk_samples))

    total_new = 0
    pure_infer_sec = 0.0
    pbar = tqdm(total=len(graphs), desc=f"Precompute[{bb_filter or 'all'}]", unit="sample")
    for start in range(0, len(graphs), chunk_samples):
        chunk = graphs[start : start + chunk_samples]
        pending: List[Dict[str, Any]] = []
        for data in chunk:
            q_text = getattr(data, "question_text", None)
            if not isinstance(q_text, str) or not q_text.strip():
                continue
            q_hash = qid_md5(q_text)
            gpath = find_json_by_question(args.json_dir, q_text)
            if not gpath:
                continue
            gjson = read_json(gpath)
            ctx = truncate(gjson.get("context", ""), max_chars=int(args.max_context_chars))

            agent_names = [str(x) for x in (getattr(data, "agent_names", []) or [])]
            if not agent_names:
                agent_names = list(agents_override.keys())

            for ag in agent_names:
                if bb_filter and f"backbone::{bb_filter}::" not in ag.lower():
                    continue
                ck = f"{q_hash}::{ag}"
                if ck in seen_keys and (not args.retry_bad or not _is_bad_answer(seen_keys[ck])):
                    continue
                cfg = agents_override.get(ag, {})
                ent_block, rel_block = subgraph_blocks(gjson, ag)
                pending.append({
                    "q_hash": q_hash,
                    "agent_id": ag,
                    "approx_len": len(ctx) + len(cfg.get("prompt", "")),
                    "job": {
                        "agent_id": ag,
                        "agent_role": cfg.get("role", ag),
                        "agent_prompt": cfg.get("prompt", ""),
                        "question": q_text,
                        "context": ctx,
                        "entity_block": ent_block,
                        "relation_block": rel_block,
                        "max_answer_words": int(args.max_answer_words),
                    },
                })

        if pending:
            # Group by agent_id first (maximizes system_prompt prefix-cache hit), then by prompt length
            pending.sort(key=lambda x: (x["agent_id"], x["approx_len"]))
            jobs = [x["job"] for x in pending]
            t_inf0 = time.time()
            answers = await llm.answer_batch_async(jobs, concurrency=args.concurrency)
            pure_infer_sec += time.time() - t_inf0
            with open(cache_path, "a", encoding="utf-8") as f:
                for item, ans in zip(pending, answers):
                    qh = item["q_hash"]
                    ag = item["agent_id"]
                    rec = {"qid_md5": qh, "agent_id": ag, "answer": ans}
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    seen_keys[f"{qh}::{ag}"] = ans
                    total_new += 1

        pbar.update(len(chunk))
    pbar.close()

    tlog = os.environ.get("AGENTROUTER_TIMING_LOG", "").strip()
    if tlog:
        with open(tlog, "a", encoding="utf-8") as tf:
            tf.write(json.dumps({"stage": f"phase2::{bb_filter or 'all'}", "pure_sec": round(pure_infer_sec, 3), "n_new": total_new}) + "\n")

    bad_in_split = 0
    total_in_split = 0
    for data in graphs:
        q_text = getattr(data, "question_text", None)
        if not isinstance(q_text, str) or not q_text.strip():
            continue
        q_hash = qid_md5(q_text)
        agent_names = [str(x) for x in (getattr(data, "agent_names", []) or [])] or list(agents_override.keys())
        for ag in agent_names:
            if bb_filter and f"backbone::{bb_filter}::" not in ag.lower():
                continue
            total_in_split += 1
            if _is_bad_answer(seen_keys.get(f"{q_hash}::{ag}", "")):
                bad_in_split += 1

    print(f"[Done] Added {total_new} new cached answers -> {cache_path}")
    print(f"[Health] Split entries for '{bb_filter or 'all'}': {total_in_split - bad_in_split}/{total_in_split} valid ({bad_in_split} empty/No answer)")


if __name__ == "__main__":
    asyncio.run(main_async(parse_args()))
