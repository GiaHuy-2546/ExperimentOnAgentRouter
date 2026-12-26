# -*- coding: utf-8 -*-
"""
Offline batch Round-2 inference worker for Mới 1 / Mới 2: one process = one model on one GPU.

Claims atomic chunk JSON files from `<work>/jobs/<llm>/`, renders the unified Round-2 prompt
via `agentrouter_train.debate_prompts.round2_messages`, runs `BatchEngine.generate` at
temperature=0.0 with KV-cache prefix sharing across `(branch, pair_id, task, group)`, and
writes per-chunk JSONL records atomically into `<work>/answers/`.
"""
import argparse
import glob
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.abspath(os.path.dirname(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", "improved"))       # the shared code; its programs run from there
sys.path[:0] = [HERE, os.path.join(HERE, ".."), ROOT, os.path.join(ROOT, "scripts")]

from agentrouter_train.batch_engine import BatchEngine
from agentrouter_train.batch_prompts import (
    KIND_CFG, LLMS, finish_reply, parse_answer, parse_reasoning, to_chat,
)
from two_agent_lib.debate_config import ROUND2_TEMPERATURE
from two_agent_lib.debate_prompts import round2_messages
from agentrouter_train.llm import OpenAILLM


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--work", required=True)
    p.add_argument("--llm", required=True, choices=sorted(LLMS))
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--deadline", type=float, default=0.0, help="Unix time after which no new chunk is taken")
    p.add_argument("--max_model_len", type=int, default=8000)
    return p.parse_args()


def claim_chunk(work: str, llm: str):
    for path in sorted(glob.glob(os.path.join(work, "jobs", llm, "*.json"))):
        taken = f"{path[:-5]}.run-{os.getpid()}"
        try:
            os.rename(path, taken)
        except OSError:
            continue
        with open(taken, encoding="utf-8") as f:
            return taken, json.load(f)
    return None


class Round2PromptBuilder:
    """Encodes Round-2 request dicts into token IDs with context-shrink safety."""

    def __init__(self, llm: str, tokenizer, max_model_len: int):
        self.llm = llm
        self.hf = str(LLMS[llm]["hf"])
        self.tok = tokenizer
        self.max_model_len = int(max_model_len)
        self.views_cache = {}

    def _ids(self, chat, prefix: str):
        text = self.tok.apply_chat_template(
            chat, tokenize=False, add_generation_prompt=True, date_string="26 Jul 2024"
        ) + prefix
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def build(self, chunk):
        lang = chunk["lang"]
        out = []
        for item in chunk["items"]:
            kind = item["kind"]
            cfg = KIND_CFG[kind]
            room = self.max_model_len - int(cfg["max_tokens"][lang]) - 8
            prefix = str(cfg["prefix"])

            system, user = round2_messages(
                lang=lang,
                kind=kind,
                question=item["question"],
                context=item["context"],
                self_ans=item["round1_ans"],
                peer_ans=item.get("peer_ans"),
                self_evidence=item.get("evidence_self"),
                peer_evidence=item.get("evidence_peer"),
            )
            ids = self._ids(to_chat(self.hf, system, user), prefix)
            shrunk = 0
            while len(ids) > room and shrunk < 6:
                user = OpenAILLM._shrink_context_in_user(user, keep_ratio=0.85)
                shrunk += 1
                ids = self._ids(to_chat(self.hf, system, user), prefix)
            if len(ids) > room:
                ids, shrunk = ids[-room:], max(shrunk, 1)

            # Share prefix KV cache across branches (C/D/E/F/G) on the same (task, kind, passage group)
            group = (item["task"], kind, item["group"])
            out.append((item, ids, group, shrunk))
        return out


def main():
    args = parse_args()
    t0 = time.time()
    engine = BatchEngine(str(LLMS[args.llm]["hf"]), **LLMS[args.llm]["engine"])
    boot = time.time() - t0
    print(f"[moi1-worker] {args.llm} ready on GPU {args.gpu} in {boot:.0f}s", flush=True)

    builder = Round2PromptBuilder(args.llm, engine.tok, args.max_model_len)
    out_dir = os.path.join(args.work, "answers")
    os.makedirs(out_dir, exist_ok=True)
    timing_path = os.path.join(args.work, "llm_timing.jsonl")

    def take():
        if args.deadline and time.time() > args.deadline:
            return None
        got = claim_chunk(args.work, args.llm)
        return None if got is None else (got[0], got[1], builder.build(got[1]))

    n_calls = 0
    with ThreadPoolExecutor(1) as pool:
        nxt = pool.submit(take)
        while True:
            got = nxt.result()
            if got is None:
                break
            nxt = pool.submit(take)
            path, chunk, reqs = got
            lang = chunk["lang"]
            kind = chunk["kind"]
            cfg = KIND_CFG[kind]
            t = time.time()
            replies = engine.generate(
                [r[1] for r in reqs],
                [r[2] for r in reqs],
                max_new=int(cfg["max_tokens"][lang]),
                stops=cfg["stop"],
                temperature=ROUND2_TEMPERATURE,
            )
            sec = time.time() - t

            name = os.path.basename(path).split(".run-")[0]
            tmp = os.path.join(out_dir, f".tmp_{args.llm}__{name}.jsonl")
            with open(tmp, "w", encoding="utf-8") as f:
                for (item, ids, _, shrunk), r in zip(reqs, replies):
                    reply = finish_reply(kind, r.text, r.stop)
                    rec = {
                        "task": item["task"],
                        "qid": item["qid"],
                        "pair_id": item["pair_id"],
                        "branch": item["branch"],
                        "agent_idx": item["agent_idx"],
                        "llm": args.llm,
                        "set": item["set"],
                        "view": item["view"],
                        "kind": kind,
                        "round1_ans": item["round1_ans"],
                        "peer_ans": item.get("peer_ans"),
                        "ans": parse_answer(reply, lang),
                        "why": parse_reasoning(reply) if kind == "reason" else "",
                        "evidence_self": item.get("evidence_self") or [],
                        "evidence_peer": item.get("evidence_peer") or [],
                        "kg_linked_self": item.get("kg_linked_self"),
                        "kg_used_self": item.get("kg_used_self"),
                        "kg_linked_peer": item.get("kg_linked_peer"),
                        "kg_used_peer": item.get("kg_used_peer"),
                        "pt": len(ids),
                        "read": r.read_tokens,
                        "ct": r.new_tokens,
                    }
                    if shrunk:
                        rec["shrunk"] = shrunk
                    if r.stop is None:
                        rec["cut_off"] = 1
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            os.replace(tmp, os.path.join(out_dir, f"{args.llm}__{name}.jsonl"))
            os.rename(path, path.split(".run-")[0] + ".done")
            n_calls += len(reqs)
            pt = sum(r.prompt_tokens for r in replies)
            read = sum(r.read_tokens for r in replies)
            ct = sum(r.new_tokens for r in replies)
            row = {
                "llm": args.llm, "gpu": args.gpu, "task": chunk["task"], "kind": kind,
                "branch": chunk.get("branch", ""), "n": len(reqs), "sec": round(sec, 2),
                "pt": pt, "read": read, "ct": ct, "boot": round(boot, 1),
            }
            with open(timing_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            print(
                f"[moi1-worker] {args.llm} gpu{args.gpu} {name}: {len(reqs)} calls {sec:.0f}s "
                f"({sec/max(len(reqs),1):.3f}s/call, {100*(1-read/max(pt,1)):.0f}% shared)",
                flush=True,
            )
    print(f"[moi1-worker] {args.llm} gpu{args.gpu} finished {n_calls} calls in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
