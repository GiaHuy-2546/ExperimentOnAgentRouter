# -*- coding: utf-8 -*-
"""
One larger LLM, one call per question: the baseline that asks whether several small LLMs are needed at all. The plan calls
this run Cũ 3.

    python scripts/run_big_llm.py --mode FULL

The model reads the same text as the small LLMs and gets the same two prompts, `raw` and `reason`, with thinking switched
off. On the current set it answers with both. The better prompt of each dataset is kept, and only that one is asked on the
confirmation set, which is counted here but not scored.

The model does not fit on one T4, so its layers are spread over two. Two batches are in flight at a time: while one is in
the second half of the layers, the other uses the first half, so neither GPU waits for the other.

Every run starts with a gate on questions of the current set: format, no thinking text, and speed.
"""
import argparse
import gc
import glob
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.abspath(os.path.dirname(__file__))
sys.path.insert(0, HERE)

import torch
from transformers import (
    AutoModelForCausalLM, AutoTokenizer, LogitsProcessor, LogitsProcessorList, StoppingCriteria, StoppingCriteriaList,
)

import run_upgrade as base
from run_confirm import BAD_FORMAT, VIEW, load_confirm, read_json, report
from run_upgrade import ROOT, TASKS, log, write_json

from agentrouter_train.batch_prompts import (
    KIND_CFG, REASON, agent_id, direct_messages, finish_reply, normalize_vi_yes_no, parse_answer, parse_reasoning, reason_messages, to_chat,
)
from agentrouter_train.text_utils import exact_match, f1_score

MODELS = {"Qwen/Qwen3.5-9B": ("qwen3p5_9b", "c202236235762e1c871ad0ccb60c8ee5ba337b9a"),
          "Qwen/Qwen3-8B": ("qwen3_8b", "b968826d9c46dd6066d109eabc6255188de91218")}        # only if the first one fails the gate
ORDER = ("hotpotqa", "vimqa", "newsqa", "viquad")            # the two main datasets first
SETS = ("raw", REASON)
MAX_HOURS = 9.0                                              # above this the smaller model is used instead, decided before the run


class Sample(LogitsProcessor):
    """Sampling at a temperature, as in the engine of the small LLMs. Adding Gumbel noise and taking the largest value draws
    from the same distribution, and a generator of its own makes a batch repeatable whatever the other batch does."""

    def __init__(self, temperature, seed):
        self.t, self.seed, self.rng, self.checked = temperature, seed, None, 0

    def __call__(self, input_ids, scores):
        scores = scores.float()
        if self.checked < 2:                                 # float16 can overflow, then every score is NaN
            self.checked += 1
            if not torch.isfinite(scores).any(-1).all():
                raise FloatingPointError("the scores are not numbers")
        if self.rng is None:
            self.rng = torch.Generator(device=scores.device).manual_seed(self.seed)
        noise = torch.rand(scores.shape, device=scores.device, generator=self.rng).clamp_min(1e-10)
        return scores / self.t - torch.log(-torch.log(noise))


class Stop(StoppingCriteria):
    def __init__(self, engine, start, stops, rows):
        self.e, self.start, self.stops, self.done = engine, start, stops, [False] * rows

    def __call__(self, input_ids, scores, **_):
        for r, t in enumerate(input_ids[:, -1].tolist()):
            if not self.done[r] and t in self.e.trigger:     # the text is only read after a token that can end a stop string
                text = self.e.tok.decode(input_ids[r, self.start:], skip_special_tokens=True)
                self.done[r] = any(s in text for s in self.stops)
        return torch.tensor(self.done, device=input_ids.device)


class Engine:
    def __init__(self, repo, sha, dtype, streams=2, budget=16000, max_rows=16):
        t = time.time()
        self.repo, self.streams, self.budget, self.max_rows = repo, streams, budget // streams, max_rows
        self.tok = AutoTokenizer.from_pretrained(repo, revision=sha)
        spread = {"device_map": "auto"} if torch.cuda.is_available() else {}
        self.model = AutoModelForCausalLM.from_pretrained(repo, revision=sha, dtype=dtype, **spread).eval()
        self.device = self.model.get_input_embeddings().weight.device
        self.pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id
        ends = {self.tok.eos_token_id, self.pad, self.tok.convert_tokens_to_ids("<|im_end|>"), self.tok.convert_tokens_to_ids("<|endoftext|>")}
        self.ends = sorted(i for i in ends if i is not None)
        last = {s[-1] for kind in ("direct", REASON) for s in KIND_CFG[kind]["stop"]}
        self.trigger = {i for i, p in enumerate(self.tok.batch_decode([[i] for i in range(len(self.tok))])) if any(c in p for c in last)}
        log(f"{repo} ready in {time.time() - t:.0f}s, {str(dtype).split('.')[-1]}, layers on {sorted({str(d) for d in getattr(self.model, 'hf_device_map', {'': self.device}).values()})}")

    def prompt(self, task, q, setting):
        lang, text = TASKS[task]["lang"], q["views"][VIEW[task]]
        if setting == REASON:
            system, user = reason_messages(lang, q["question"], text)
        else:
            role = roles(lang)[agent_id("qwen2p5_3b", setting)]
            system, user = direct_messages(lang, role["role"], role["prompt"], q["question"], text)
        chat = self.tok.apply_chat_template(to_chat(self.repo, system, user), tokenize=False, add_generation_prompt=True, enable_thinking=False)
        return self.tok(chat + str(KIND_CFG[kind_of(setting)]["prefix"]), add_special_tokens=False)["input_ids"]

    @torch.inference_mode()
    def generate(self, prompts, kind, lang, seed):
        """[(text, stop string or 'eos' or None, tokens written)]"""
        cfg, width = KIND_CFG[kind], max(map(len, prompts))
        ids = torch.full((len(prompts), width), self.pad, dtype=torch.long)
        mask = torch.zeros((len(prompts), width), dtype=torch.long)
        for i, p in enumerate(prompts):
            ids[i, width - len(p):], mask[i, width - len(p):] = torch.tensor(p), 1
        out = self.model.generate(
            input_ids=ids.to(self.device), attention_mask=mask.to(self.device), max_new_tokens=int(cfg["max_tokens"][lang]), do_sample=False,
            pad_token_id=self.pad, eos_token_id=self.ends, logits_processor=LogitsProcessorList([Sample(float(cfg["temperature"]), seed)]),
            stopping_criteria=StoppingCriteriaList([Stop(self, width, cfg["stop"], len(prompts))]))[:, width:].tolist()
        replies = []
        for row in out:
            n = next((i for i, t in enumerate(row) if t in self.ends), len(row))
            text = self.tok.decode(row[:n], skip_special_tokens=True)
            hits = [(text.find(s), -len(s), s) for s in cfg["stop"] if s in text]
            if hits:
                at, _, s = min(hits)
                replies.append((text[:at], s, n))
            else:
                replies.append((text, "eos" if n < len(row) else None, n))
        return replies

    def answer(self, batch, kind, lang, seed):
        try:
            return self.generate([p for _, p in batch], kind, lang, seed)
        except torch.OutOfMemoryError:
            if len(batch) == 1:
                raise
        gc.collect()
        torch.cuda.empty_cache()
        k = len(batch) // 2
        return self.answer(batch[:k], kind, lang, seed) + self.answer(batch[k:], kind, lang, seed + 1)

    def batches(self, items):
        """Prompts of similar length together: at most `max_rows` rows and `budget` tokens, padding included."""
        out, cur = [], []
        for x in sorted(items, key=lambda x: -len(x[1])):
            if cur and (len(cur) == self.max_rows or (len(cur) + 1) * len(cur[0][1]) > self.budget):
                out.append(cur)
                cur = []
            cur.append(x)
        return out + [cur] if cur else out


ROLES = {}


def roles(lang):
    if lang not in ROLES:
        ROLES[lang] = {a["id"]: a for a in read_json(os.path.join(ROOT, "prompts", "roles_vi.json" if lang == "vi" else "roles.json"))}
    return ROLES[lang]


def kind_of(setting):
    return REASON if setting == REASON else "direct"


# --------------------------------------------------------------------------------------------------
class Work:
    def __init__(self, folder, llm, end):
        self.folder, self.llm, self.end, self.lock = folder, llm, end, threading.Lock()
        self.got, self.seconds, self.calls = {}, defaultdict(float), defaultdict(int)
        os.makedirs(os.path.join(folder, "answers"), exist_ok=True)
        old = glob.glob(f"/kaggle/input/**/{os.path.basename(folder)}/answers/{llm}__*.jsonl", recursive=True)
        for path in sorted(old) + sorted(glob.glob(os.path.join(folder, "answers", f"{llm}__*.jsonl"))):
            with open(path, encoding="utf-8") as f:
                for r in map(json.loads, f):
                    self.got[r["task"], r["set"], r["qid"]] = r
        if old:
            log(f"{len(self.got)} answers taken over from an earlier session")
            for task in ORDER:
                for setting in SETS:
                    self.write([r for k, r in self.got.items() if k[:2] == (task, setting)], task, setting)

    def write(self, rows, task, setting):
        with open(os.path.join(self.folder, "answers", f"{self.llm}__{task}_{setting}.jsonl"), "a", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)

    def ask(self, engine, task, questions, setting):
        """Answers what is still missing. Returns False when the time is over."""
        lang, kind, t0 = TASKS[task]["lang"], kind_of(setting), time.time()
        items = [(q["qid"], engine.prompt(task, q, setting)) for q in questions if (task, setting, q["qid"]) not in self.got]
        n = {"done": 0}

        def one(numbered):
            i, batch = numbered
            if time.time() > self.end:
                return
            rows = []
            for (qid, p), (text, stop, ct) in zip(batch, engine.answer(batch, kind, lang, i)):
                reply = finish_reply(kind, text, stop)
                r = {"task": task, "qid": qid, "llm": self.llm, "set": setting, "view": VIEW[task], "kind": kind, "pt": len(p), "ct": ct,
                     "ans": parse_answer(reply, lang)}
                if kind == REASON:
                    r["why"] = parse_reasoning(reply)
                if stop is None:
                    r["cut_off"] = 1
                if "<think>" in text or "</think>" in text:
                    r["thought"] = 1
                rows.append(r)
            with self.lock:
                self.write(rows, task, setting)
                self.got.update({(task, setting, r["qid"]): r for r in rows})
                n["done"] += len(rows)

        with ThreadPoolExecutor(engine.streams) as pool:
            for _ in pool.map(one, enumerate(engine.batches(items))):
                pass
        sec = time.time() - t0
        self.seconds[task, setting] += sec
        self.calls[task, setting] += n["done"]
        if items:
            log(f"{task} {setting}: {n['done']}/{len(items)} calls in {sec / 60:.1f} min, {sec / max(n['done'], 1):.2f}s each")
        return n["done"] == len(items)


def gate(engine, work, current, confirm):
    """16 questions of each dataset with both prompts. Returns (ok, Markdown table, hours needed at most)."""
    rows, hours = [], 0.0
    for task in ORDER:
        by_len = sorted(current[task], key=lambda q: -len(q["views"][VIEW[task]]))
        some = by_len[:2] + by_len[2::max(1, (len(by_len) - 2) // 14)][:14]                 # the two longest and an even spread
        each = {}
        for setting in SETS:
            t = time.time()
            work.ask(engine, task, some, setting)
            each[setting] = (time.time() - t) / len(some)
            rows += [work.got[task, setting, q["qid"]] for q in some]
        hours += (len(current[task]) * sum(each.values()) + len(confirm[task]) * max(each.values())) / 3600
    bad = sum("cut_off" in r or "thought" in r or r["ans"] == "No answer" for r in rows)
    checks = [("Đáp án hỏng định dạng hoặc có phần suy nghĩ", bad <= BAD_FORMAT * len(rows), f"{bad}/{len(rows)}, cho phép tối đa {BAD_FORMAT:.0%}"),
              ("Thời gian cả phần này", hours <= MAX_HOURS, f"nhiều nhất khoảng {hours:.1f} giờ, cho phép tối đa {MAX_HOURS:.0f}")]
    for what, passed, note in checks:
        log(f"gate | {'ĐẠT ' if passed else 'HỎNG'} | {what}: {note}")
    table = "\n".join(["| Kiểm tra | Kết quả | Chi tiết |", "| :-- | :-- | :-- |"] + [f"| {a} | {'đạt' if b else '**HỎNG**'} | {c} |" for a, b, c in checks])
    return all(c[1] for c in checks), table, hours


def score(work, task, questions):
    """Current set only: mean F1 and EM of each prompt."""
    clean = (lambda a, q: normalize_vi_yes_no(a, q["question"])) if task == "vimqa" else (lambda a, q: a)
    out = {}
    for setting in SETS:
        pairs = [(clean(work.got[task, setting, q["qid"]]["ans"], q), q["gold"]) for q in questions]
        out[setting] = {"f1": 100 * sum(f1_score(*p) for p in pairs) / len(pairs), "em": 100 * sum(exact_match(*p) for p in pairs) / len(pairs)}
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", required=True, choices=["TEST", "FULL"])
    p.add_argument("--model", default="Qwen/Qwen3.5-9B", choices=sorted(MODELS))
    p.add_argument("--work", default="/kaggle/working/cu_3")
    p.add_argument("--hours", type=float, default=11.0, help="No new batch is started after this")
    p.add_argument("--streams", type=int, default=2, help="Batches in flight at the same time")
    a = p.parse_args()
    folder = os.path.abspath(a.work)
    os.makedirs(folder, exist_ok=True)
    os.chdir(ROOT)
    os.environ.update(HF_HUB_DISABLE_PROGRESS_BARS="1", HF_DATASETS_DISABLE_PROGRESS_BARS="1", TOKENIZERS_PARALLELISM="false")
    llm, sha = MODELS[a.model]
    title = f"# Cũ 3: {a.model}, 1 call ({a.mode})\n\n"
    with ThreadPoolExecutor(1) as pool:                      # the questions are prepared while the model is downloaded
        later = pool.submit(lambda: ({t: base.prepare(t, "FULL", os.path.join(tempfile.gettempdir(), "cu_3_current"), 0) for t in ORDER}, {t: load_confirm(t) for t in ORDER}))
        passed, table, hours, dtype = False, "", 0.0, None
        for dtype in (torch.float16, torch.bfloat16):
            work = Work(folder, llm, base.T0 + a.hours * 3600)
            engine = Engine(a.model, sha, dtype, a.streams)
            current, confirm = later.result()
            try:
                passed, table, hours = gate(engine, work, current, confirm)
            except FloatingPointError as e:
                log(f"{str(dtype).split('.')[-1]} does not work here: {e}")
                table = "Điểm của model bị tràn số."
            if passed or hours > MAX_HOURS:                  # another number format does not make it faster
                break
            del engine
            gc.collect()
            torch.cuda.empty_cache()
            for path in glob.glob(os.path.join(folder, "answers", f"{llm}__*.jsonl")):
                os.remove(path)                              # answers in a broken number format are not kept
    if not passed or a.mode == "TEST":
        other = 'Đổi dòng MODEL ở ô đầu thành "Qwen/Qwen3-8B" rồi chạy lại' if a.model == "Qwen/Qwen3.5-9B" else "Gửi log này cho chủ dự án"
        log("CỔNG KIỂM TRA: " + ("ĐẠT" if passed else "HỎNG, dừng lại. " + other))
        report(folder, title + f"Bước tự kiểm tra: **{'đạt' if passed else 'HỎNG. ' + other}**\n\n{table}")
        sys.exit(0 if passed else 1)
    log(f"CỔNG KIỂM TRA: ĐẠT, bắt đầu chạy phần chính, nhiều nhất khoảng {hours:.1f} giờ. Từ đây có thể tắt máy")

    choice, lines, missing = {}, ["| Bộ | Loại | Cần | Có | |", "| :-- | :-- | --: | --: | :-- |"], 0
    scores = ["| Bộ | Trả lời thẳng | Suy luận | Prompt dùng cho tập xác nhận |", "| :-- | --: | --: | :-- |"]
    for task in ORDER:
        full = all([work.ask(engine, task, current[task], s) for s in SETS])
        rows = [("Đáp án, tập hiện tại, 2 prompt", 2 * len(current[task]), sum((task, s, q["qid"]) in work.got for s in SETS for q in current[task]))]
        if full:
            choice[task] = score(work, task, current[task])
            best = REASON if choice[task][REASON]["f1"] > choice[task]["raw"]["f1"] else "raw"
            choice[task]["chosen"] = best
            write_json(choice, os.path.join(folder, "prompt_choice.json"))
            scores.append(f"| {task} | {choice[task]['raw']['f1']:.1f} | {choice[task][REASON]['f1']:.1f} | {'suy luận' if best == REASON else 'trả lời thẳng'} |")
            log(f"{task}: F1 on the current set, raw {choice[task]['raw']['f1']:.1f}, reason {choice[task][REASON]['f1']:.1f}, {best} is kept")
            work.ask(engine, task, confirm[task], best)
            rows.append(("Đáp án, tập xác nhận, 1 prompt", len(confirm[task]), sum((task, best, q["qid"]) in work.got for q in confirm[task])))
        else:
            rows.append(("Đáp án, tập xác nhận, 1 prompt", len(confirm[task]), 0))
        for what, want, there in rows:
            missing += want - there
            lines.append(f"| {task} | {what} | {want} | {there} | {'đủ' if there == want else '**THIẾU**'} |")
    verdict = "ĐỦ output, không cần chạy lại" if not missing else \
        "THIẾU output. Gắn output của lần chạy này vào Input (Add Input → Notebook Output) rồi chạy lại notebook, máy chỉ làm phần thiếu"
    spent = (time.time() - base.T0) / 3600
    write_json({"run": "cu_3", "part": "3", "mode": a.mode, "model": a.model, "revision": sha, "dtype": str(dtype), "thinking": False, "streams": a.streams,
                "code": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip(),
                "complete": not missing, "hours": round(spent, 2),
                "seconds_per_call": {f"{t}/{s}": round(work.seconds[t, s] / n, 3) for (t, s), n in work.calls.items() if n}}, os.path.join(folder, "run.json"))
    report(folder, title + f"**{verdict}.** Phiên này chạy {spent:.1f} giờ.\n\n" + "\n".join(lines) + "\n\n## F1 trên tập hiện tại, để chọn prompt\n\n" + "\n".join(scores)
           + "\n\nTập xác nhận chưa chấm điểm: chỉ mở sau khi đã chốt hệ thống mới.\n\n## Bước tự kiểm tra\n\n" + table)
    log(f"{verdict} | total {spent:.1f} h")
    sys.exit(0 if not missing else 1)


if __name__ == "__main__":
    main()
