# -*- coding: utf-8 -*-
"""
One larger LLM, one call per question: the baseline that asks whether several small LLMs are needed at all. The plan calls
this run Cũ 3.

    python scripts/run_big_llm.py --mode FULL

The model reads the same text as the small LLMs and gets the same two prompts, `raw` and `reason`, with thinking switched
off. On the current (validation) set it answers with both. The better prompt of each dataset is kept, and only that one is
asked on the confirmation (test) set, which is counted here but NEVER scored.

The model does not fit on one T4, so its layers are spread over two T4 GPUs with `device_map="auto"` and memory headroom
reserved on GPU 0 for embeddings/logits. By default `--streams 1` runs one length-sorted batch at a time (safe for
Accelerate-sharded hybrid Gated-DeltaNet layers without multi-threaded state races).

Every run starts with an isolated gate (in `<work>/gate/`) on 16 validation questions per dataset: format, no thinking
text, and projected speed. Resumed answers in `<work>/answers/` are never touched by the gate.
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
import warnings
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.abspath(os.path.dirname(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import torch

import run_upgrade as base
from run_confirm import BAD_FORMAT, VIEW, load_confirm, read_json, report
from run_upgrade import ROOT, TASKS, log, write_json

from agentrouter_train.batch_prompts import (
    KIND_CFG, REASON, agent_id, direct_messages, finish_reply, normalize_vi_yes_no, parse_answer, parse_reasoning, reason_messages, to_chat,
)
from agentrouter_train.llm import OpenAILLM
from agentrouter_train.text_utils import exact_match, f1_score

MODELS = {"Qwen/Qwen3.5-9B": ("qwen3p5_9b", "c202236235762e1c871ad0ccb60c8ee5ba337b9a"),
          "Qwen/Qwen3-8B": ("qwen3_8b", "b968826d9c46dd6066d109eabc6255188de91218")}        # only if the first one fails the gate
ORDER = ("hotpotqa", "vimqa", "newsqa", "viquad")            # the two main datasets first
SETS = ("raw", REASON)
MAX_HOURS = 9.0                                              # above this the smaller model is used instead, decided before the run
MAX_MODEL_LEN = 8000


class Sample:
    """Sampling at a temperature, as in the engine of the small LLMs. Adding Gumbel noise and taking the largest value draws
    from the same distribution, and a generator of its own makes a batch repeatable whatever the other batch does."""

    def __init__(self, temperature, seed):
        self.t, self.seed, self.rng, self.checked = float(temperature), int(seed), None, 0

    def __call__(self, input_ids, scores):
        scores = scores.float()
        if self.checked < 2:                                 # float16 can overflow, then every score is NaN
            self.checked += 1
            if not torch.isfinite(scores).any(-1).all():
                raise FloatingPointError("the scores are not numbers")
        if self.rng is None or self.rng.device != scores.device:
            self.rng = torch.Generator(device=scores.device).manual_seed(self.seed)
        noise = torch.rand(scores.shape, device=scores.device, generator=self.rng).clamp_min(1e-10)
        return scores / self.t - torch.log(-torch.log(noise))


class Stop:
    """Stop each row once one of the stop strings appears after a trigger token."""

    def __init__(self, engine, start, stops, rows):
        self.e, self.start, self.stops, self.done = engine, start, stops, [False] * rows

    def __call__(self, input_ids, scores, **_):
        for r, t in enumerate(input_ids[:, -1].tolist()):
            if not self.done[r] and t in self.e.trigger:     # the text is only read after a token that can end a stop string
                text = self.e.tok.decode(input_ids[r, self.start:], skip_special_tokens=True)
                self.done[r] = any(s in text for s in self.stops)
        return torch.tensor(self.done, dtype=torch.bool, device=input_ids.device)


def _as_hf_processors(sample_proc, stop_crit):
    """Wrap plain-callable Sample/Stop as Transformers LogitsProcessorList/StoppingCriteriaList when available."""
    from transformers import LogitsProcessor, LogitsProcessorList, StoppingCriteria, StoppingCriteriaList

    class _SampleLP(LogitsProcessor):
        def __call__(self, input_ids, scores):
            return sample_proc(input_ids, scores)

    class _StopSC(StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs):
            return stop_crit(input_ids, scores, **kwargs)

    return LogitsProcessorList([_SampleLP()]), StoppingCriteriaList([_StopSC()])


def _resolve_end_ids(tok):
    """Return sorted valid EOS/pad token IDs without accidentally adding unk_token_id."""
    vocab = tok.get_vocab() if hasattr(tok, "get_vocab") else {}
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    ends = {tok.eos_token_id, pad}
    for special in ("<|im_end|>", "<|endoftext|>"):
        if special in vocab:
            tid = tok.convert_tokens_to_ids(special)
            if tid is not None and tid != getattr(tok, "unk_token_id", None):
                ends.add(tid)
    return pad, sorted(int(i) for i in ends if i is not None)


def _gpu_info():
    if not torch.cuda.is_available():
        return {"gpu_name": "cpu", "gpu_count": 0}
    names = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    return {"gpu_name": ", ".join(sorted(set(names))), "gpu_count": len(names)}


def _balanced_max_memory():
    """Return balanced per-GPU max_memory leaving headroom on GPU 0 for embeddings/lm_head/logits."""
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        return None
    n = torch.cuda.device_count()
    mem = {}
    for i in range(n):
        total_gib = torch.cuda.get_device_properties(i).total_memory / (1024 ** 3)
        # Keep extra headroom on GPU 0 (embeddings, lm_head, logits, activations)
        frac = 0.65 if i == 0 else 0.78
        mem[i] = f"{max(1.0, total_gib * frac):.1f}GiB"
    return mem


class Engine:
    def __init__(self, repo, sha, dtype, streams=1, budget=10000, max_rows=8, max_model_len=MAX_MODEL_LEN):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        t = time.time()
        self.repo, self.streams = repo, max(1, int(streams))
        self.budget = max(2048, int(budget) // self.streams)
        self.max_rows = max(1, int(max_rows))
        self.max_model_len = int(max_model_len)
        self.tok = AutoTokenizer.from_pretrained(repo, revision=sha)

        load_kw = {"revision": sha, "low_cpu_mem_usage": True}
        if torch.cuda.is_available():
            load_kw["device_map"] = "auto"
            mm = _balanced_max_memory()
            if mm is not None:
                load_kw["max_memory"] = mm
                log(f"Using balanced max_memory={mm}")

        # Compatibility across transformers 4.x (`torch_dtype`) and 5.x (`dtype`), preferring `sdpa`
        model = None
        last_err = None
        for attn in ("sdpa", None):
            for dtype_key in ("dtype", "torch_dtype"):
                kw = dict(load_kw)
                kw[dtype_key] = dtype
                if attn is not None:
                    kw["attn_implementation"] = attn
                try:
                    model = AutoModelForCausalLM.from_pretrained(repo, **kw).eval()
                    break
                except TypeError as e:
                    last_err = e
                    continue
                except (ValueError, NotImplementedError) as e:
                    last_err = e
                    if attn == "sdpa":
                        break
                    raise
            if model is not None:
                break
        if model is None:
            raise last_err if last_err is not None else RuntimeError(f"Failed to load {repo}")

        self.model = model
        self.device = self.model.get_input_embeddings().weight.device
        self.pad, self.ends = _resolve_end_ids(self.tok)
        last = {s[-1] for kind in ("direct", REASON) for s in KIND_CFG[kind]["stop"]}
        self.trigger = {i for i, p in enumerate(self.tok.batch_decode([[i] for i in range(len(self.tok))])) if any(c in p for c in last)}
        dev_map = sorted({str(d) for d in getattr(self.model, "hf_device_map", {"": self.device}).values()})
        if torch.cuda.is_available():
            vram = ", ".join(
                f"gpu{i}={torch.cuda.memory_allocated(i) / (1024 ** 3):.1f}/{torch.cuda.get_device_properties(i).total_memory / (1024 ** 3):.1f}GiB"
                for i in range(torch.cuda.device_count())
            )
        else:
            vram = "cpu"
        log(f"{repo} ready in {time.time() - t:.0f}s, {str(dtype).split('.')[-1]}, streams={self.streams}, budget={self.budget}, max_rows={self.max_rows}, layers on {dev_map} | {vram}")

    def _encode_chat(self, system, user, prefix):
        msgs = to_chat(self.repo, system, user)
        try:
            chat = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            chat = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        return self.tok(chat + prefix, add_special_tokens=False)["input_ids"]

    def prompt(self, task, q, setting):
        lang, text = TASKS[task]["lang"], q["views"][VIEW[task]]
        kind = kind_of(setting)
        cfg = KIND_CFG[kind]
        if setting == REASON:
            system, user = reason_messages(lang, q["question"], text)
        else:
            role = roles(lang)[agent_id("qwen2p5_3b", setting)]
            system, user = direct_messages(lang, role["role"], role["prompt"], q["question"], text)
        prefix = str(cfg["prefix"])
        room = self.max_model_len - int(cfg["max_tokens"][lang]) - 8
        ids = self._encode_chat(system, user, prefix)
        shrunk = 0
        while len(ids) > room and shrunk < 6:
            user = OpenAILLM._shrink_context_in_user(user, keep_ratio=0.85)
            shrunk += 1
            ids = self._encode_chat(system, user, prefix)
        if len(ids) > room:
            ids, shrunk = ids[-room:], max(shrunk, 1)
        return ids, shrunk

    @torch.inference_mode()
    def generate(self, prompts, kind, lang, seed):
        """[(text, stop string or 'eos' or None, tokens written)]"""
        cfg, width = KIND_CFG[kind], max(map(len, prompts))
        ids = torch.full((len(prompts), width), self.pad, dtype=torch.long)
        mask = torch.zeros((len(prompts), width), dtype=torch.long)
        for i, p in enumerate(prompts):
            ids[i, width - len(p):], mask[i, width - len(p):] = torch.tensor(p, dtype=torch.long), 1
        lp, sc = _as_hf_processors(Sample(float(cfg["temperature"]), seed), Stop(self, width, cfg["stop"], len(prompts)))
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*generation flags.*")
            warnings.filterwarnings("ignore", message=".*temperature.*")
            warnings.filterwarnings("ignore", message=".*top_p.*")
            out = self.model.generate(
                input_ids=ids.to(self.device),
                attention_mask=mask.to(self.device),
                max_new_tokens=int(cfg["max_tokens"][lang]),
                do_sample=False,
                pad_token_id=self.pad,
                eos_token_id=self.ends,
                logits_processor=lp,
                stopping_criteria=sc,
            )[:, width:].tolist()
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
            return self.generate([p for _, p, _ in batch], kind, lang, seed)
        except torch.OutOfMemoryError:
            if len(batch) == 1:
                raise
            max_len = max(len(p) for _, p, _ in batch)
            self.budget = max(2048, int(self.budget * 0.75))
            self.max_rows = max(1, min(self.max_rows - 1, len(batch) // 2))
            log(f"OOM with rows={len(batch)}, max_prompt_len={max_len}; splitting & shrinking to budget={self.budget}, max_rows={self.max_rows}")
        gc.collect()
        if torch.cuda.is_available():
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
    def __init__(self, folder, llm, end, include_kaggle_input=True, kaggle_input_root="/kaggle/input"):
        self.folder, self.llm, self.end, self.lock = folder, llm, end, threading.Lock()
        self.got, self.seconds, self.calls, self.tokens_out, self.tokens_in = {}, defaultdict(float), defaultdict(int), defaultdict(int), defaultdict(int)
        self.ans_dir = os.path.join(folder, "answers")
        os.makedirs(self.ans_dir, exist_ok=True)
        base_name = os.path.basename(folder)
        old = glob.glob(f"{kaggle_input_root}/**/{base_name}/answers/{llm}__*.jsonl", recursive=True) if include_kaggle_input else []
        zips = glob.glob(f"{kaggle_input_root}/**/{base_name}_*.zip", recursive=True) if include_kaggle_input else []
        local = sorted(glob.glob(os.path.join(self.ans_dir, f"{llm}__*.jsonl")))
        had_any = bool(old or zips or local)

        def _ingest_lines(lines):
            for line in lines:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                self.got[r["task"], r["set"], r["qid"]] = r

        # Load zipped archives from earlier sessions (when CLEAN_LOOSE_OUTPUT=True removed loose folders)
        for zp in sorted(zips):
            try:
                with zipfile.ZipFile(zp, "r") as zf:
                    for name in sorted(zf.namelist()):
                        norm = name.replace("\\", "/")
                        fname = os.path.basename(norm)
                        if not norm.endswith(".jsonl") or fname.startswith(".tmp_"):
                            continue
                        if (norm.startswith(f"answers/{llm}__") or f"/answers/{llm}__" in norm):
                            with zf.open(name) as f:
                                _ingest_lines(line.decode("utf-8") for line in f)
            except zipfile.BadZipFile:
                log(f"WARNING: skipping corrupted resume zip {zp}")

        for path in sorted(old) + local:
            if os.path.basename(path).startswith(".tmp_"):
                continue
            with open(path, encoding="utf-8") as f:
                _ingest_lines(f)

        if had_any:
            # Rewrite every per-(task, set) file atomically once so repeated resumes never duplicate JSONL rows.
            by_key = defaultdict(list)
            for (t, s, _), r in sorted(self.got.items()):
                by_key[t, s].append(r)
            for (t, s), rows in by_key.items():
                self.rewrite(rows, t, s)
            if old or zips:
                log(f"{len(self.got)} deduplicated answers loaded (including earlier Kaggle sessions / zips)")
            else:
                log(f"{len(self.got)} deduplicated answers loaded from local {self.ans_dir}")

    def _path(self, task, setting):
        return os.path.join(self.ans_dir, f"{self.llm}__{task}_{setting}.jsonl")

    def rewrite(self, rows, task, setting):
        path = self._path(task, setting)
        tmp = f"{path}.tmp{os.getpid()}"
        with open(tmp, "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        os.replace(tmp, path)

    def write(self, rows, task, setting):
        with open(self._path(task, setting), "a", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)

    def ask(self, engine, task, questions, setting):
        """Answers what is still missing. Returns False when the time is over."""
        lang, kind, t0 = TASKS[task]["lang"], kind_of(setting), time.time()
        items = []
        for q in questions:
            if (task, setting, q["qid"]) not in self.got:
                p, shrunk = engine.prompt(task, q, setting)
                items.append((q["qid"], p, shrunk))
        n = {"done": 0, "pt": 0, "ct": 0}

        def one(numbered):
            i, batch = numbered
            if time.time() > self.end:
                return
            rows = []
            for (qid, p, shrunk), (text, stop, ct) in zip(batch, engine.answer(batch, kind, lang, i)):
                reply = finish_reply(kind, text, stop)
                r = {"task": task, "qid": qid, "llm": self.llm, "set": setting, "view": VIEW[task], "kind": kind, "pt": len(p), "ct": ct,
                     "ans": parse_answer(reply, lang)}
                if kind == REASON:
                    r["why"] = parse_reasoning(reply)
                if shrunk:
                    r["shrunk"] = shrunk
                if stop is None:
                    r["cut_off"] = 1
                if "<think>" in text or "</think>" in text:
                    r["thought"] = 1
                rows.append(r)
            with self.lock:
                self.write(rows, task, setting)
                self.got.update({(task, setting, r["qid"]): r for r in rows})
                n["done"] += len(rows)
                n["pt"] += sum(r["pt"] for r in rows)
                n["ct"] += sum(r["ct"] for r in rows)

        batches = engine.batches(items)
        if engine.streams <= 1:
            for item in enumerate(batches):
                one(item)
                if torch.cuda.is_available() and (item[0] + 1) % 20 == 0:
                    torch.cuda.empty_cache()
        else:
            with ThreadPoolExecutor(engine.streams) as pool:
                for _ in pool.map(one, enumerate(batches)):
                    pass
        sec = time.time() - t0
        self.seconds[task, setting] += sec
        self.calls[task, setting] += n["done"]
        self.tokens_in[task, setting] += n["pt"]
        self.tokens_out[task, setting] += n["ct"]
        if items:
            tps = n["ct"] / max(sec, 1e-6)
            log(f"{task} {setting}: {n['done']}/{len(items)} calls in {sec / 60:.1f} min, {sec / max(n['done'], 1):.2f}s/call, {tps:.1f} out-tok/s")
        return n["done"] == len(items)


def gate(engine, gate_work, current, confirm):
    """16 questions of each dataset with both prompts in an isolated gate folder. Returns (ok, Markdown table, hours)."""
    rows, hours = [], 0.0
    for task in ORDER:
        by_len = sorted(current[task], key=lambda q: -len(q["views"][VIEW[task]]))
        some = by_len[:2] + by_len[2::max(1, (len(by_len) - 2) // 14)][:14]                 # the two longest and an even spread
        each = {}
        for setting in SETS:
            t = time.time()
            gate_work.ask(engine, task, some, setting)
            each[setting] = (time.time() - t) / len(some)
            rows += [gate_work.got[task, setting, q["qid"]] for q in some]
        hours += (len(current[task]) * sum(each.values()) + len(confirm[task]) * max(each.values())) / 3600
    bad = sum("cut_off" in r or "thought" in r or r["ans"] == "No answer" for r in rows)
    checks = [("Đáp án hỏng định dạng hoặc có phần suy nghĩ", bad <= BAD_FORMAT * len(rows), f"{bad}/{len(rows)}, cho phép tối đa {BAD_FORMAT:.0%}"),
              ("Thời gian cả phần này", hours <= MAX_HOURS, f"nhiều nhất khoảng {hours:.1f} giờ, cho phép tối đa {MAX_HOURS:.0f}")]
    for what, passed, note in checks:
        log(f"gate | {'ĐẠT ' if passed else 'HỎNG'} | {what}: {note}")
    table = "\n".join(["| Kiểm tra | Kết quả | Chi tiết |", "| :-- | :-- | :-- |"] + [f"| {a} | {'đạt' if b else '**HỎNG**'} | {c} |" for a, b, c in checks])
    return all(c[1] for c in checks), table, hours


def score(work, task, questions):
    """Current (validation) set only: mean F1 and EM of each prompt."""
    clean = (lambda a, q: normalize_vi_yes_no(a, q["question"])) if task == "vimqa" else (lambda a, q: a)
    out = {}
    for setting in SETS:
        pairs = [(clean(work.got[task, setting, q["qid"]]["ans"], q), q["gold"]) for q in questions]
        out[setting] = {"f1": 100 * sum(f1_score(*p) for p in pairs) / len(pairs), "em": 100 * sum(exact_match(*p) for p in pairs) / len(pairs)}
    return out


def _dtype_candidates(spec):
    if spec == "fp16":
        return (torch.float16,)
    if spec == "bf16":
        return (torch.bfloat16,)
    return (torch.float16, torch.bfloat16)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", required=True, choices=["TEST", "FULL"])
    p.add_argument("--model", default="Qwen/Qwen3.5-9B", choices=sorted(MODELS))
    p.add_argument("--work", default="/kaggle/working/cu_3")
    p.add_argument("--hours", type=float, default=11.0, help="No new batch is started after this")
    p.add_argument("--streams", type=int, default=1, help="Concurrent batches (default 1: safe on device_map='auto')")
    p.add_argument("--budget", type=int, default=10000, help="Max padded prompt tokens per batch")
    p.add_argument("--max_rows", type=int, default=8, help="Max sequences per batch")
    p.add_argument("--dtype", default="auto", choices=["auto", "fp16", "bf16"])
    a = p.parse_args()
    folder = os.path.abspath(a.work)
    os.makedirs(folder, exist_ok=True)
    os.chdir(ROOT)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.environ.update(HF_HUB_DISABLE_PROGRESS_BARS="1", HF_DATASETS_DISABLE_PROGRESS_BARS="1", TOKENIZERS_PARALLELISM="false")
    llm, sha = MODELS[a.model]
    gpu = _gpu_info()
    title = f"# Cũ 3: {a.model}, 1 call ({a.mode})\n\n"
    gate_dir = os.path.join(folder, "gate")

    with ThreadPoolExecutor(1) as pool:                      # the questions are prepared while the model is downloaded
        later = pool.submit(lambda: ({t: base.prepare(t, "FULL", os.path.join(tempfile.gettempdir(), "cu_3_current"), 0) for t in ORDER}, {t: load_confirm(t) for t in ORDER}))
        passed, table, hours, dtype = False, "", 0.0, None
        engine = None
        for dtype in _dtype_candidates(a.dtype):
            # Gate runs in its own isolated folder so fp16->bf16 retries never wipe resumed answers.
            if os.path.isdir(gate_dir):
                for path in glob.glob(os.path.join(gate_dir, "answers", f"{llm}__*.jsonl")):
                    os.remove(path)
            gate_work = Work(gate_dir, llm, base.T0 + a.hours * 3600, include_kaggle_input=False)
            engine = Engine(a.model, sha, dtype, streams=a.streams, budget=a.budget, max_rows=a.max_rows)
            current, confirm = later.result()
            try:
                passed, table, hours = gate(engine, gate_work, current, confirm)
            except FloatingPointError as e:
                log(f"{str(dtype).split('.')[-1]} does not work here: {e}")
                table = "Điểm của model bị tràn số."
            if passed or hours > MAX_HOURS:                  # another number format does not make it faster
                break
            del engine
            engine = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    if not passed or a.mode == "TEST":
        other = 'Đổi dòng MODEL ở ô đầu thành "Qwen/Qwen3-8B" rồi chạy lại' if a.model == "Qwen/Qwen3.5-9B" else "Gửi log này cho chủ dự án"
        log("CỔNG KIỂM TRA: " + ("ĐẠT" if passed else "HỎNG, dừng lại. " + other))
        report(folder, title + f"Bước tự kiểm tra: **{'đạt' if passed else 'HỎNG. ' + other}**\n\nGPU: `{gpu['gpu_name']}` ×{gpu['gpu_count']}\n\n{table}")
        sys.exit(0 if passed else 1)

    log(f"CỔNG KIỂM TRA: ĐẠT, bắt đầu chạy phần chính, nhiều nhất khoảng {hours:.1f} giờ. Từ đây có thể tắt máy")
    work = Work(folder, llm, base.T0 + a.hours * 3600, include_kaggle_input=True)

    choice, lines, missing = {}, ["| Bộ | Loại | Cần | Có | |", "| :-- | :-- | --: | --: | :-- |"], 0
    scores = ["| Bộ | Trả lời thẳng | Suy luận | Prompt dùng cho tập test |", "| :-- | --: | --: | :-- |"]
    for task in ORDER:
        full = all([work.ask(engine, task, current[task], s) for s in SETS])
        rows = [("Đáp án, tập validation, 2 prompt", 2 * len(current[task]), sum((task, s, q["qid"]) in work.got for s in SETS for q in current[task]))]
        if full:
            choice[task] = score(work, task, current[task])
            best = REASON if choice[task][REASON]["f1"] > choice[task]["raw"]["f1"] else "raw"
            choice[task]["chosen"] = best
            write_json(choice, os.path.join(folder, "prompt_choice.json"))
            scores.append(f"| {task} | {choice[task]['raw']['f1']:.1f} | {choice[task][REASON]['f1']:.1f} | {'suy luận' if best == REASON else 'trả lời thẳng'} |")
            log(f"{task}: F1 on the current set, raw {choice[task]['raw']['f1']:.1f}, reason {choice[task][REASON]['f1']:.1f}, {best} is kept")
            work.ask(engine, task, confirm[task], best)
            rows.append(("Đáp án, tập test, 1 prompt", len(confirm[task]), sum((task, best, q["qid"]) in work.got for q in confirm[task])))
        else:
            rows.append(("Đáp án, tập test, 1 prompt", len(confirm[task]), 0))
        for what, want, there in rows:
            missing += want - there
            lines.append(f"| {task} | {what} | {want} | {there} | {'đủ' if there == want else '**THIẾU**'} |")
    verdict = "ĐỦ output, không cần chạy lại" if not missing else \
        "THIẾU output. Gắn output của lần chạy này vào Input (Add Input → Notebook Output) rồi chạy lại notebook, máy chỉ làm phần thiếu"
    spent = (time.time() - base.T0) / 3600
    total_calls = sum(work.calls.values())
    total_sec = sum(work.seconds.values())
    total_out = sum(work.tokens_out.values())
    overall_spc = round(total_sec / total_calls, 3) if total_calls else None
    overall_tps = round(total_out / total_sec, 1) if total_sec else None
    run_meta = {
        "run": "cu_3",
        "part": "3",
        "mode": a.mode,
        "model": a.model,
        "revision": sha,
        "dtype": str(dtype),
        "thinking": False,
        "streams": a.streams,
        "budget": a.budget,
        "max_rows": a.max_rows,
        "gpu_name": gpu["gpu_name"],
        "gpu_count": gpu["gpu_count"],
        "code": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip(),
        "complete": not missing,
        "hours": round(spent, 2),
        "overall_seconds_per_call": overall_spc,
        "overall_tokens_per_sec": overall_tps,
        "seconds_per_call": {f"{t}/{s}": round(work.seconds[t, s] / n, 3) for (t, s), n in work.calls.items() if n},
        "tokens_per_sec": {f"{t}/{s}": round(work.tokens_out[t, s] / work.seconds[t, s], 1) for (t, s), n in work.calls.items() if n and work.seconds[t, s] > 0},
    }
    write_json(run_meta, os.path.join(folder, "run.json"))
    speed_line = f"GPU: `{gpu['gpu_name']}` ×{gpu['gpu_count']} | Tốc độ trung bình: `{overall_spc}` s/call, `{overall_tps}` out-tok/s."
    report(folder, title + f"**{verdict}.** Phiên này chạy {spent:.1f} giờ.\n\n{speed_line}\n\n" + "\n".join(lines) + "\n\n## F1 trên tập validation, để chọn prompt\n\n" + "\n".join(scores)
           + "\n\nTập test chưa chấm điểm: chỉ mở sau khi đã chốt hệ thống mới.\n\n## Bước tự kiểm tra\n\n" + table)
    log(f"{verdict} | total {spent:.1f} h")
    sys.exit(0 if not missing else 1)


if __name__ == "__main__":
    main()
