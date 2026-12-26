# -*- coding: utf-8 -*-
"""
Offline batch inference: one process = one model on one GPU.

The process takes request chunks from `<work>/jobs/<llm>/` until none is left. Two processes can serve the same
model, so the GPU that finishes first helps with what remains and both GPUs stay busy until the end.
There is no HTTP server: `BatchEngine` sees a whole chunk at once, reads shared text once and fills the GPU by itself.
"""
import argparse
import glob
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from agentrouter_train.batch_engine import BatchEngine
from agentrouter_train.batch_prompts import (
    KIND_CFG, LLMS, agent_id, direct_messages, finish_reply, parse_answer, parse_reasoning, reason_messages, to_chat,
)
from agentrouter_train.llm import OpenAILLM
from agentrouter_train.routing_utils import parse_backbone_role
from agentrouter_train.text_utils import normalize_space


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--work", required=True)
    p.add_argument("--llm", required=True, choices=sorted(LLMS))
    p.add_argument("--gpu", type=int, default=0, help="Only used in the timing log")
    p.add_argument("--deadline", type=float, default=0.0, help="Unix time after which no new chunk is taken")
    p.add_argument("--max_model_len", type=int, default=8000)
    p.add_argument("--leave_gb", type=float, default=0.0, help="GPU memory left to the entity extraction while it runs on this GPU")
    return p.parse_args()


# --------------------------------------------------------------------------------------------------
# Chunk queue on disk. Renaming a file is atomic, so a chunk can only be taken once.
# --------------------------------------------------------------------------------------------------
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


class PromptBuilder:
    """Turns (question, setting) pairs into token ids."""

    def __init__(self, work: str, llm: str, tokenizer, max_model_len: int):
        self.work, self.llm, self.hf = work, llm, str(LLMS[llm]["hf"])
        self.tok, self.max_model_len = tokenizer, max_model_len
        self.questions, self.link_inputs, self.roles = {}, {}, {}
        for lang, path in (("en", "prompts/roles.json"), ("vi", "prompts/roles_vi.json")):
            with open(path, encoding="utf-8") as f:
                self.roles[lang] = {a["id"]: a for a in json.load(f)}
        self.link_agents = None

    def _task(self, task: str):
        if task not in self.questions:
            with open(os.path.join(self.work, task, "questions.json"), encoding="utf-8") as f:
                self.questions[task] = {q["qid"]: q for q in json.load(f)}
        return self.questions[task]

    def _messages(self, chunk, qid: str, setting: str):
        task, kind, lang = chunk["task"], chunk["kind"], chunk["lang"]
        q = self._task(task)[qid]
        if kind == "direct":
            # Models added later (not in the roles file) use the same prompt text as the other models.
            role = self.roles[lang].get(agent_id(self.llm, setting)) or self.roles[lang][agent_id("qwen2p5_3b", setting)]
            return direct_messages(lang, role["role"], role["prompt"], q["question"], q["views"][chunk["view"]])
        if kind == "reason":
            return reason_messages(lang, q["question"], q["views"][chunk["view"]])
        if kind == "qtype":
            from enrich_question_type_llm import PROMPT_TEMPLATE
            return "You are a strict classifier.", PROMPT_TEMPLATE.format(question=q["question"], context=normalize_space(q["context"])[:2000])
        raise ValueError(kind)

    def _link_chat(self, chunk, qid: str, agent: str):
        from graph_build.agents import link_messages, load_agents
        if self.link_agents is None:
            self.link_agents = {a["id"]: a for a in load_agents(None)}
        task = chunk["task"]
        if task not in self.link_inputs:
            with open(os.path.join(self.work, task, "link_inputs.json"), encoding="utf-8") as f:
                self.link_inputs[task] = json.load(f)
        x, a = self.link_inputs[task][qid], self.link_agents[agent]
        return link_messages(a, x["question"], x["context"], x["names"], x["meta"], None, int(a["top_k"]), self.hf, chunk["lang"])

    def _ids(self, chat, prefix: str):
        # Llama's template writes today's date into the prompt. A fixed date keeps runs of different days comparable.
        text = self.tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True, date_string="26 Jul 2024") + prefix
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def build(self, chunk):
        """[(qid, setting, token ids, sharing group, how often the context had to be shortened)]"""
        kind, lang, task = chunk["kind"], chunk["lang"], chunk["task"]
        cfg = KIND_CFG[kind]
        room = self.max_model_len - int(cfg["max_tokens"][lang]) - 8
        asked = {i[0] for i in chunk["items"]}
        several = len({self._task(task)[q]["group"] for q in asked}) < 0.9 * len(asked)     # several questions per passage
        out = []
        for qid, setting in chunk["items"]:
            shrunk = 0
            if kind == "links":
                ids = self._ids(self._link_chat(chunk, qid, setting), str(cfg["prefix"]))
                if len(ids) > room:
                    ids, shrunk = ids[:room], 1
                group = (qid, parse_backbone_role(setting)[0])      # 24 requests on one question, 6 per backbone
            else:
                system, user = self._messages(chunk, qid, setting)
                ids = self._ids(to_chat(self.hf, system, user), str(cfg["prefix"]))
                while len(ids) > room and shrunk < 6:
                    user, shrunk = OpenAILLM._shrink_context_in_user(user, keep_ratio=0.85), shrunk + 1
                    ids = self._ids(to_chat(self.hf, system, user), str(cfg["prefix"]))
                group = (setting, self._task(task)[qid]["group"]) if several else (setting,)
            out.append((qid, setting, ids, group, shrunk))
        return out


def main():
    args = parse_args()
    t0 = time.time()
    engine = BatchEngine(str(LLMS[args.llm]["hf"]), **LLMS[args.llm]["engine"])
    boot = time.time() - t0
    print(f"[worker] {args.llm} ready on GPU {args.gpu} in {boot:.0f}s", flush=True)

    builder = PromptBuilder(args.work, args.llm, engine.tok, args.max_model_len)
    out_dir = os.path.join(args.work, "answers")
    os.makedirs(out_dir, exist_ok=True)
    timing_path = os.path.join(args.work, "llm_timing.jsonl")

    def take():
        if args.deadline and time.time() > args.deadline:
            return None
        got = claim_chunk(args.work, args.llm)
        return None if got is None else (got[0], got[1], builder.build(got[1]))

    n_calls = 0
    with ThreadPoolExecutor(1) as pool:         # the next chunk is prepared while the GPU works on this one
        nxt = pool.submit(take)
        while True:
            got = nxt.result()
            if got is None:
                break
            nxt = pool.submit(take)
            path, chunk, reqs = got
            kind, lang = chunk["kind"], chunk["lang"]
            cfg = KIND_CFG[kind]
            engine.set_memory(args.leave_gb if os.path.exists(os.path.join(args.work, "extracting")) else 0.0)
            t = time.time()
            replies = engine.generate([r[2] for r in reqs], [r[3] for r in reqs], max_new=int(cfg["max_tokens"][lang]),
                                      stops=cfg["stop"], temperature=float(cfg["temperature"]))
            sec = time.time() - t

            name = os.path.basename(path).split(".run-")[0]
            tmp = os.path.join(out_dir, f".tmp_{args.llm}__{name}.jsonl")
            with open(tmp, "w", encoding="utf-8") as f:
                for (qid, setting, ids, _, shrunk), r in zip(reqs, replies):
                    reply = finish_reply(kind, r.text, r.stop)
                    rec = {"task": chunk["task"], "qid": qid, "llm": args.llm, "set": setting, "view": chunk["view"],
                           "kind": kind, "pt": len(ids), "ct": r.new_tokens}
                    if shrunk:
                        rec["shrunk"] = shrunk
                    if r.stop is None:
                        rec["cut_off"] = 1
                    if kind in ("direct", "reason"):
                        rec["ans"] = parse_answer(reply, lang)
                        if kind == "reason":
                            rec["why"] = parse_reasoning(reply)
                    else:
                        rec["raw"] = reply
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            os.replace(tmp, os.path.join(out_dir, f"{args.llm}__{name}.jsonl"))
            os.rename(path, path.split(".run-")[0] + ".done")
            n_calls += len(reqs)
            pt, ct, read = sum(r.prompt_tokens for r in replies), sum(r.new_tokens for r in replies), sum(r.read_tokens for r in replies)
            row = {"llm": args.llm, "gpu": args.gpu, "task": chunk["task"], "kind": kind, "view": chunk["view"], "n": len(reqs),
                   "sec": round(sec, 2), "pt": pt, "read": read, "ct": ct, "boot": round(boot, 1)}
            with open(timing_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            print(f"[worker] {args.llm} gpu{args.gpu} {name}: {len(reqs)} calls {sec:.0f}s ({sec/len(reqs):.3f}s each, "
                  f"{read/max(sec, 1e-9):.0f} tokens read/s, {ct/max(sec, 1e-9):.0f} written/s, {100*(1-read/max(pt,1)):.0f}% shared)", flush=True)
    print(f"[worker] {args.llm} gpu{args.gpu} finished {n_calls} calls in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
