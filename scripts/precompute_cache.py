# -*- coding: utf-8 -*-
"""
Precompute agent answers cache (`agent_answers_cache.jsonl`) for one backbone at a time
(or all backbones), compatible with `AgentTrainer.py` and local vLLM / OpenAI-compatible servers.
"""
import sys
import os
import json
import asyncio
import hashlib
import argparse
from typing import Dict, Any, List

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from tqdm import tqdm
from agentrouter_train import OpenAILLM, load_pyg, find_json_by_question, read_json, truncate, subgraph_blocks


def qid_md5(question_text: str) -> str:
    return hashlib.md5(question_text.encode("utf-8")).hexdigest()[:12]


def load_cache(cache_path: str) -> set:
    seen = set()
    if os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                    seen.add(f"{rec['qid_md5']}::{rec['agent_id']}")
                except Exception:
                    continue
    return seen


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
    )
    if not llm.available():
        raise RuntimeError("LLM client not available. Set OPENAI_BASE_URL (for vLLM), TOGETHER_API_KEY, or OPENAI_API_KEY.")
    llm.set_agents(agents_override)

    graphs = load_pyg(args.pt_path)
    bb_filter = args.backbone.strip().lower()

    total_new = 0
    for data in tqdm(graphs, desc=f"Precompute[{bb_filter or 'all'}]"):
        q_text = getattr(data, "question_text", None)
        if not isinstance(q_text, str) or not q_text.strip():
            continue
        q_hash = qid_md5(q_text)
        gpath = find_json_by_question(args.json_dir, q_text)
        if not gpath:
            continue
        gjson = read_json(gpath)
        ctx = truncate(gjson.get("context", ""))

        agent_names = [str(x) for x in (getattr(data, "agent_names", []) or [])]
        if not agent_names:
            agent_names = list(agents_override.keys())

        jobs = []
        job_agents = []
        for ag in agent_names:
            if bb_filter and f"backbone::{bb_filter}::" not in ag.lower():
                continue
            ck = f"{q_hash}::{ag}"
            if ck in seen_keys:
                continue
            cfg = agents_override.get(ag, {})
            ent_block, rel_block = subgraph_blocks(gjson, ag)
            jobs.append({
                "agent_id": ag,
                "agent_role": cfg.get("role", ag),
                "agent_prompt": cfg.get("prompt", ""),
                "question": q_text,
                "context": ctx,
                "entity_block": ent_block,
                "relation_block": rel_block,
                "max_answer_words": 20,
            })
            job_agents.append(ag)

        if not jobs:
            continue

        answers = await llm.answer_batch_async(jobs, concurrency=args.concurrency)
        with open(cache_path, "a", encoding="utf-8") as f:
            for ag, ans in zip(job_agents, answers):
                rec = {"qid_md5": q_hash, "agent_id": ag, "answer": ans}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                seen_keys.add(f"{q_hash}::{ag}")
                total_new += 1

    print(f"[Done] Added {total_new} new cached answers -> {cache_path}")


if __name__ == "__main__":
    asyncio.run(main_async(parse_args()))
