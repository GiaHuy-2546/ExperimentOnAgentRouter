# -*- coding: utf-8 -*-
"""
One upgrade run on a Kaggle T4 x2 session, from datasets to report.

    python scripts/run_upgrade.py --run hotpotqa --mode FULL

Two loops, one per GPU, always pick the most useful work that is ready: LLM answers, graph building, router training.
No GPU waits for the other one: when a model is finished, the free GPU helps with the model that has the most work left,
or starts training routers. Entity extraction needs little memory and runs next to the first LLM of one GPU.

Everything is saved as it is produced. After `--hours` no new LLM work is started, so the routers and the report still
fit in the session.
"""
import argparse
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from collections import Counter, defaultdict

HERE = os.path.abspath(os.path.dirname(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from agentrouter_train.batch_prompts import BASE_LLMS, LLMS, REASON, SETTINGS, agent_id
from agentrouter_train.evidence import build_views, evidence_kept
from agentrouter_train.text_utils import normalize_space

T0 = time.time()

# --------------------------------------------------------------------------------------------------
# What is compared
# --------------------------------------------------------------------------------------------------
RUNS = {"hotpotqa": ["hotpotqa"], "vimqa": ["vimqa"], "single": ["newsqa", "viquad"],
        "vi_reasoning": ["vimqa", "viquad"],                 # run 2 and the ViQuAD half of run 3 with a repaired prompt, see --reuse
        "fill_vimqa": ["vimqa"],                             # what the runs above left out, so all datasets share one set of
        "fill_rest": ["viquad", "hotpotqa", "newsqa"],       # teams, readings and routers. Both need --reuse and --redo none
        "fill_formula": ["hotpotqa", "newsqa"]}              # English routers on formula edges; needs --reuse and --redo none
EN_SPLITS = [("train", 0, 500), ("validation", 0, 200)]
VI_SPLITS = [("train", 0, 500), ("validation", 0, 100), ("test", 0, 100)]
LEAN = ("raw", REASON)

TASKS = {
    # `readings` are the rows of the 2x2 table: how the agents read today, and the fixed reading.
    "hotpotqa": dict(lang="en", budget=3500, splits=EN_SPLITS, readings=("cut", "graph"), links=True,
                     llms=BASE_LLMS, direct={"cut": SETTINGS, "graph": SETTINGS, "tfidf": ("raw",), "full": ("raw",)}, reason=("graph",)),
    "newsqa": dict(lang="en", budget=3500, splits=EN_SPLITS, readings=("cut", "full"), links=True,
                   llms=BASE_LLMS, direct={"cut": SETTINGS, "full": SETTINGS}, reason=("full",)),
    "vimqa": dict(lang="vi", budget=4000, splits=VI_SPLITS, readings=("cut", "graph"), links=True,
                  llms=BASE_LLMS + ("vylinh_3b",), direct={"cut": SETTINGS, "graph": SETTINGS, "tfidf": ("raw",), "full": ("raw",)},
                  reason=("cut", "graph"), skip={("phi3p5_mini", "tfidf"), ("phi3p5_mini", "full"), ("vylinh_3b", "cut"),
                                                 ("vylinh_3b", "tfidf"), ("vylinh_3b", "full")}),
    "viquad": dict(lang="vi", budget=3500, splits=VI_SPLITS, readings=("cut",), links=True,
                   llms=BASE_LLMS, direct={"cut": SETTINGS}, reason=("cut",)),
}

# Seconds of one T4 per answer on a 3,500-character text, used to share the work and to show the time left. As soon as a
# model has finished its first chunk, its own measured speed is used instead.
GUESS = {"qwen2p5_3b": 0.40, "llama3p2_3b": 0.44, "phi3p5_mini": 0.65, "gemma2_2b": 0.46, "vylinh_3b": 0.40}
KIND_FACTOR = {"direct": 1.0, "reason": 1.4, "links": 0.4, "qtype": 0.3}
BOOT = 90.0
CHUNK_SECONDS = 240.0
SIDE_GB = 4.0                                                # GPU memory left to the entity extraction


def log(msg):
    print(f"[{(time.time() - T0) / 60:6.1f}m] {msg}", flush=True)


def write_json(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False)
    os.replace(tmp, path)


# --------------------------------------------------------------------------------------------------
# Questions and readings
# --------------------------------------------------------------------------------------------------
def prepare(task, mode, work, test_n):
    from graph_build.dataloaders import load_data_samples
    cfg, rows = TASKS[task], []
    for split, a, b in cfg["splits"]:
        got = load_data_samples(task, split=split, max_samples=10 ** 9, start=a, end=b)
        if mode == "TEST":
            # A test run must also meet the longest passages, which are the ones that can overflow a model.
            by_len = sorted(range(len(got)), key=lambda i: -len(got[i]["context"]))[:2]
            keep = sorted(set(by_len) | set(range(max(1, test_n * (b - a) // 700))))
            got = [got[i] for i in keep]
        rows += [dict(r, split=split) for r in got]

    modes = sorted(set(cfg["direct"]) | set(cfg["reason"]))
    out, seen = [], set()
    for r in rows:
        question = normalize_space(r["question"])
        qid = hashlib.md5(question.encode("utf-8")).hexdigest()[:12]
        if qid in seen:
            continue
        seen.add(qid)
        views = build_views(question, r["context"], cfg["budget"], modes)
        out.append({
            "qid": qid, "id": int(r["id"]), "split": r["split"], "question": question, "gold": normalize_space(r["answer"]),
            "context": r["context"], "qtype": r.get("qtype", ""), "chars": len(normalize_space(r["context"])),
            "group": hashlib.md5(normalize_space(r["context"]).encode("utf-8")).hexdigest()[:12],
            "views": views, "kept": {m: evidence_kept(v, r.get("evidence") or []) for m, v in views.items()},
        })
    out.sort(key=lambda q: (q["group"], q["qid"]))          # questions on one passage stay next to each other
    write_json(out, os.path.join(work, task, "questions.json"))
    long = sum(q["chars"] > cfg["budget"] for q in out)
    log(f"{task}: {len(out)} questions on {len({q['group'] for q in out})} passages, {long} longer than {cfg['budget']} characters")
    return out


class Run:
    def __init__(self, args):
        self.a = args
        self.work = os.path.abspath(args.work)
        self.tasks = RUNS[args.run]
        self.test = args.mode == "TEST"
        self.lock = threading.RLock()
        self.questions = {}
        self.side = args.gpus - 1                            # GPU that also runs the entity extraction, None when that is done
        self.todo_build = list(self.tasks)
        self.extracted, self.built, self.table_done = set(), set(), set()
        self.has_extract = set()                             # datasets whose entities come from an earlier run
        self.no_graph = set()                                # datasets whose graphs failed: votes are still scored, routers are not
        self.busy = Counter()                                # running LLM processes per model
        self.boots = Counter()
        self.crashes = Counter()
        self.other = 0                                       # running extraction, build or training jobs
        self.util, self.stop = [], False
        self.end_llm = T0 + args.hours * 3600 - (300 if self.test else 5400)
        self.end = T0 + args.hours * 3600
        self.logs = os.path.join(self.work, "logs")
        for d in ("jobs", "answers", "router/jobs", "router/out", "logs"):
            os.makedirs(os.path.join(self.work, d), exist_ok=True)

    # ------------------------------------------------------------------ LLM chunks
    def add_chunks(self, task, kind, llm, view, settings, prio, qids=None):
        lang = TASKS[task]["lang"]
        qs = [q["qid"] for q in self.questions[task]] if qids is None else list(qids)
        if kind == "links":
            items = [(q, s) for q in qs for s in settings]   # the 24 requests of one question share most of their text
        else:
            items = [(q, s) for s in settings for q in qs]
        items = [i for i in items if (task, i[0], llm, i[1], view, kind) not in self.have]
        rate = GUESS[llm] * KIND_FACTOR[kind] * (0.35 if task == "newsqa" else 1.7 if view == "full" else 1.0)
        if lang == "vi":
            rate *= 2.2 if llm == "phi3p5_mini" else 1.3     # Vietnamese takes more tokens, for Phi twice as many
        # Chunks of about four minutes: long enough to batch well, short enough that both GPUs finish close together.
        size = max(120, min(1440, 24 * round(CHUNK_SECONDS / rate / 24)))
        for n, k in enumerate(range(0, len(items), size)):
            part = items[k:k + size]
            name = f"{prio:02d}_{task}_{kind}_{view}_{n:02d}"
            est = len(part) * rate
            write_json({"llm": llm, "task": task, "kind": kind, "view": view, "lang": lang, "items": part, "est": est},
                       os.path.join(self.work, "jobs", llm, name + ".json"))

    def plan_answers(self, task):
        cfg = TASKS[task]
        first, second = cfg["readings"][-1], cfg["readings"][0]
        skip = cfg.get("skip", set())
        for llm in cfg["llms"]:
            for view, settings in cfg["direct"].items():
                if (llm, view) in skip:
                    continue
                qids = None
                if task == "newsqa" and view == "full":       # a passage that was never cut reads the same both ways
                    qids = [q["qid"] for q in self.questions[task] if q["chars"] > cfg["budget"]]
                main = view in cfg["readings"]
                prio = (10 if view == first else 12) if main else 30
                self.add_chunks(task, "direct", llm, view, ("raw",), prio, qids)
                rest = tuple(s for s in settings if s != "raw") if llm in BASE_LLMS else ()      # added models only answer directly
                if rest:
                    self.add_chunks(task, "direct", llm, view, rest, 20 if view == first else 22, qids)
            for view in cfg["reason"]:
                if (llm, view) not in skip:
                    self.add_chunks(task, REASON, llm, view, (REASON,), 14 if view == first else 24)
        if task == "newsqa":
            self.add_chunks(task, "qtype", "qwen2p5_3b", "context", ("qtype",), 6)

    def load_have(self):
        """Answers of an earlier, interrupted run of the same kind are reused instead of computed again."""
        self.have = set()
        for path in glob.glob(os.path.join(self.work, "answers", "*.jsonl")):
            with open(path, encoding="utf-8") as f:
                for line in f:
                    r = json.loads(line)
                    self.have.add((r["task"], r["qid"], r["llm"], r["set"], r["view"], r["kind"]))
        if self.have:
            log(f"{len(self.have)} answers found from an earlier run, they are not computed again")

    def reuse(self, task):
        """Take over what a finished run already has for this dataset, except the kind of answers that is asked again."""
        mine = {q["qid"]: q for q in self.questions[task]}
        found = [p for root in self.a.reuse for p in sorted(glob.glob(os.path.join(root, "**", task, "questions.json"), recursive=True))]
        if not found:
            sys.exit(f"Không tìm thấy kết quả cũ của {task} trong {self.a.reuse}. Hãy gắn output của run trước rồi chạy lại")

        def rank(path):                                      # the run with repaired answers comes before the run it repairs
            info = os.path.join(os.path.dirname(os.path.dirname(path)), "run.json")
            if not os.path.exists(info):
                return False, False
            with open(info, encoding="utf-8") as f:
                info = json.load(f)
            return info["mode"] == "FULL", bool(info.get("redo"))
        best = max(found, key=rank)
        old = os.path.dirname(os.path.dirname(best))
        with open(best, encoding="utf-8") as f:
            before = {q["qid"]: q for q in json.load(f)}
        # An old answer only counts when the agents read exactly the same text.
        same = {i for i, q in mine.items() if i in before and before[i]["views"] == q["views"] and before[i]["context"] == q["context"]}
        if len(same) < 0.97 * len(mine):
            sys.exit(f"{task}: chỉ {len(same)}/{len(mine)} câu hỏi trùng với run cũ ở {old}, không dùng lại được")
        key = lambda r: (r["task"], r["qid"], r["llm"], r["set"], r["view"], r["kind"])
        n = 0
        with open(os.path.join(self.work, "answers", f"reused_{task}.jsonl"), "a", encoding="utf-8") as out:
            for path in sorted(glob.glob(os.path.join(old, "answers", "*.jsonl"))):
                with open(path, encoding="utf-8") as f:
                    for line in f:
                        r = json.loads(line)
                        if r["task"] == task and r["kind"] != self.a.redo and r["qid"] in same and key(r) not in self.have:
                            self.have.add(key(r))
                            out.write(line)
                            n += 1
        timing = os.path.join(old, "llm_timing.jsonl")
        if n and os.path.exists(timing):                     # n is 0 when this run itself was interrupted and started again
            with open(timing, encoding="utf-8") as f, open(os.path.join(self.work, "llm_timing.jsonl"), "a", encoding="utf-8") as out:
                out.writelines(line for line in f if json.loads(line)["task"] == task and json.loads(line)["kind"] != self.a.redo)
        extract = os.path.join(old, task, "extract.json")
        if os.path.exists(extract):
            with open(extract, encoding="utf-8") as f:
                entities = json.load(f)
            if set(mine) <= same & set(entities):
                write_json({i: entities[i] for i in mine}, os.path.join(self.work, task, "extract.json"))
                self.has_extract.add(task)
        routers = 0
        if set(mine) == set(before) == same and self.a.redo == "none":
            # Same questions and same answers: routers that are already trained are kept, `make_tables` checks their answers.
            for path in glob.glob(os.path.join(old, "router", f"table_{task}_*.json")) + glob.glob(os.path.join(old, "router", "out", f"{task}__*")):
                shutil.copy(path, os.path.join(self.work, os.path.relpath(path, old)))
                routers += path.endswith(".npz")
        log(f"{task}: {n} answers{' and the entities' if task in self.has_extract else ''} taken from {old}, {routers} trained routers kept"
            + ("" if self.a.redo == "none" else f", only '{self.a.redo}' is asked again"))

    def chunks(self, llm=None, state="json"):
        return sorted(glob.glob(os.path.join(self.work, "jobs", llm or "*", f"*.{state}")))

    def left(self, llm):
        """Estimated seconds of work nobody has taken yet."""
        total = 0.0
        for path in self.chunks(llm):
            try:
                with open(path, encoding="utf-8") as f:
                    c = json.load(f)
                total += len(c["items"]) * self.rate(llm, c)
            except (OSError, ValueError):
                pass
        return total

    def rate(self, llm, c):
        n = s = 0.0
        path = os.path.join(self.work, "llm_timing.jsonl")
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                for line in f:
                    r = json.loads(line)
                    if r["llm"] == llm and r["kind"] == c["kind"] and r["task"] == c["task"] and (r["view"] == c["view"] or c["view"] != "full"):
                        n, s = n + r["n"], s + r["sec"]
        return s / n if n else c["est"] / max(len(c["items"]), 1)

    # ------------------------------------------------------------------ jobs
    def sh(self, name, cmd, gpu):
        path = os.path.join(self.logs, name + ".log")
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONIOENCODING="utf-8", TOKENIZERS_PARALLELISM="false",
                   HF_HUB_DISABLE_PROGRESS_BARS="1", OMP_NUM_THREADS="1", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
        t = time.time()
        with open(path, "a", encoding="utf-8") as f:
            f.write(f"$ {' '.join(map(str, cmd))}\n")
            f.flush()
            rc = subprocess.run([sys.executable, "-u", *map(str, cmd)], stdout=f, stderr=subprocess.STDOUT, env=env, cwd=ROOT).returncode
        if rc:
            with open(path, encoding="utf-8", errors="replace") as f:
                tail = f.read().splitlines()[-25:]
            log(f"{name} FAILED (exit code {rc}) after {time.time() - t:.0f}s\n    " + "\n    ".join(x[:300] for x in tail))
        return rc, time.time() - t

    def extract_all(self, gpu):
        flag = os.path.join(self.work, "extracting")         # LLM workers on this GPU leave some memory while the file exists
        open(flag, "w").close()
        for task in self.tasks:
            self.job_extract(task, gpu)
        os.remove(flag)
        self.side = None

    def job_extract(self, task, gpu):
        cfg = TASKS[task]
        if task in self.has_extract:
            asked = [(q["qid"], agent_id(b, s)) for q in self.questions[task] for b in BASE_LLMS for s in SETTINGS] if cfg["links"] else []
            if any((task, q, "qwen2p5_3b", a, "original", "links") not in self.have for q, a in asked):
                rc, sec = self.sh(f"inputs_{task}", ["scripts/graph_stage.py", "inputs", "--work", self.work, "--task", task, "--lang", cfg["lang"]], gpu)
                if rc:
                    return self.give_up_graphs(task)
                with self.lock:
                    self.add_chunks(task, "links", "qwen2p5_3b", "original", [agent_id(b, s) for b in BASE_LLMS for s in SETTINGS], 4)
            with self.lock:
                self.extracted.add(task)
            return
        rc, sec = self.sh(f"extract_{task}", ["scripts/graph_stage.py", "extract", "--work", self.work, "--task", task,
                                              "--lang", cfg["lang"], "--links", int(cfg["links"])], gpu)
        if rc:
            return self.give_up_graphs(task)
        log(f"{task}: entities extracted on GPU {gpu} in {sec:.0f}s")
        with self.lock:
            if cfg["links"]:
                self.add_chunks(task, "links", "qwen2p5_3b", "original", [agent_id(b, s) for b in BASE_LLMS for s in SETTINGS], 4)
            self.extracted.add(task)

    @staticmethod
    def give_back(paths):
        """Work of a process that died goes back to the queue once. A second death on the same item drops it."""
        for path in paths:
            name, pid = path.rsplit(".run-", 1)
            if os.path.exists(f"/proc/{pid}"):
                continue                                     # another process still works on it
            os.rename(path, f"{name}.dropped" if name.endswith("_again") else f"{name}_again.json")

    def give_up_graphs(self, task):
        with self.lock:
            self.no_graph.add(task)
            self.todo_build = [t for t in self.todo_build if t != task]
            self.failed = f"no graphs for {task}"

    def job_llm(self, llm, gpu):
        self.boots[llm] += 1
        name = f"llm_{llm}_gpu{gpu}_{self.boots[llm]}"
        rc, sec = self.sh(name, ["scripts/llm_worker.py", "--work", self.work, "--llm", llm, "--gpu", gpu, "--deadline", self.end_llm,
                                 "--max_model_len", 4096 if llm == "phi3p5_mini" else 8000, "--leave_gb", SIDE_GB if gpu == self.side else 0], gpu)
        with self.lock:
            if rc:
                self.crashes[llm] += 1
                self.give_back(self.chunks(llm, "run-*"))
        log(f"{llm} on GPU {gpu} stopped after {sec:.0f}s")

    def job_build(self, task, gpu):
        cfg = TASKS[task]
        rc, sec = self.sh(f"graphs_{task}", ["scripts/graph_stage.py", "build", "--work", self.work, "--task", task, "--lang", cfg["lang"],
                                             "--links", int(cfg["links"]), "--llms", ",".join(cfg["llms"]), "--graphs", self.a.graphs], gpu)
        if rc:
            return self.give_up_graphs(task)
        log(f"{task}: graphs built on GPU {gpu} in {sec:.0f}s")
        with self.lock:
            self.built.add(task)

    def job_train(self, gpu):
        cmd = ["scripts/router_cv.py", "--work", self.work, "--graphs", self.a.graphs, "--deadline", self.end]
        self.boots["router"] += 1
        n = self.boots["router"]
        threads = [threading.Thread(target=self.sh, args=(f"router_gpu{gpu}_{n}_{i}", cmd, gpu)) for i in range(self.a.trainers)]
        t = time.time()
        for x in threads:
            x.start()
        for x in threads:
            x.join()
        with self.lock:
            self.give_back(glob.glob(os.path.join(self.work, "router", "jobs", "*.run-*")))
        log(f"router training on GPU {gpu} paused after {time.time() - t:.0f}s, {len(glob.glob(os.path.join(self.work, 'router', 'out', '*.npz')))} routers done")

    # ------------------------------------------------------------------ which job comes next
    def llm_open(self):
        return time.time() < self.end_llm

    def answers_ready(self, task, kinds):
        """No chunk of this dataset and kind is running, or waiting for a model that still works."""
        if not self.llm_open() and not sum(self.busy.values()):
            return True
        alive = [m for m in LLMS if self.crashes[m] < 3 or self.busy[m]]
        pend = [p for m in alive for p in self.chunks(m) + self.chunks(m, "run-*")]
        return not any(f"_{task}_{k}_" in os.path.basename(p) for p in pend for k in kinds)

    def next_job(self, gpu):
        with self.lock:
            if self.llm_open():
                left = {m: self.left(m) for m in LLMS if self.crashes[m] < 3}
                left = {m: s for m, s in left.items() if s > 0}
                fresh = {m: s for m, s in left.items() if not self.busy[m]}
                if fresh:
                    # The longest model first. Models that still wait for a download come later, and Phi, which needs the
                    # most memory per token, does not share its GPU with the extraction.
                    ready = {m: s for m, s in fresh.items() if m in self.downloaded} or fresh
                    if gpu == self.side:
                        ready = {m: s for m, s in ready.items() if m != "phi3p5_mini"} or ready
                    m = max(ready, key=ready.get)
                    return m, lambda: self.job_llm(m, gpu)
                help_ = {m: s for m, s in left.items() if s > 2.2 * BOOT}
                if help_:
                    m = max(help_, key=help_.get)
                    return m, lambda: self.job_llm(m, gpu)
            for task in self.todo_build:
                if task in self.extracted and self.answers_ready(task, ("links", "qtype")):
                    self.todo_build.remove(task)
                    return "other", lambda: self.job_build(task, gpu)
            self.add_router_jobs()
            if glob.glob(os.path.join(self.work, "router", "jobs", "*.json")):
                return "other", lambda: self.job_train(gpu)
            waiting = self.side is not None or self.todo_build or sum(self.busy.values()) or self.other or len(self.table_done) < len(self.tasks)
            return ("wait", None) if waiting else (None, None)

    def add_router_jobs(self):
        from upgrade_report import make_tables
        for task in self.tasks:
            ready = task in self.built or task in self.no_graph
            if task in self.table_done or not ready or not self.answers_ready(task, ("direct", REASON)):
                continue
            jobs = make_tables(self.work, task, TASKS[task], seeds=self.a.seeds, folds=5, epochs=2 if self.test else None)
            jobs = [] if task in self.no_graph else jobs
            for i, j in enumerate(jobs):
                write_json(j, os.path.join(self.work, "router", "jobs", f"{i:03d}_{j['name']}.json"))
            self.table_done.add(task)
            log(f"{task}: {len(jobs)} router trainings queued")

    def slot(self, gpu):
        try:
            while time.time() < self.end + 1200:
                kind, job = self.next_job(gpu)
                if kind is None:
                    return
                if kind == "wait":
                    time.sleep(2)
                    continue
                with self.lock:
                    self.busy[kind] += kind != "other"
                    self.other += kind == "other"
                try:
                    job()
                finally:
                    with self.lock:
                        self.busy[kind] -= kind != "other"
                        self.other -= kind == "other"
        except Exception as e:
            import traceback
            log(f"GPU {gpu} loop stopped: {type(e).__name__}: {e}\n{traceback.format_exc()}")
            self.failed = f"{type(e).__name__}: {e}"

    # ------------------------------------------------------------------ background: downloads, GPU meter, status line
    def download(self):
        """In processes of their own: a download inside this process stops every other thread until it is finished."""
        code = ("import sys; from huggingface_hub import snapshot_download as get; "
                "get(sys.argv[1], allow_patterns=['*.json', '*.safetensors', '*.model', '*.txt', '*.jinja', '*.py'], ignore_patterns=['original/*', '*consolidated*'])")
        want = {m for t in self.tasks for m in TASKS[t]["llms"]}
        for m in sorted(want, key=lambda m: -GUESS[m]):
            for attempt in range(3):
                t = time.time()
                r = subprocess.run([sys.executable, "-c", code, str(LLMS[m]["hf"])], capture_output=True, text=True, errors="replace",
                                   env=dict(os.environ, HF_HUB_DISABLE_PROGRESS_BARS="1"), preexec_fn=lambda: os.nice(10))
                if r.returncode == 0:
                    self.downloaded.add(m)
                    log(f"{m} downloaded in {time.time() - t:.0f}s")
                    break
                log(f"download of {m} failed, attempt {attempt + 1}: {r.stderr.strip()[-300:]}")
                time.sleep(10)

    def monitor(self):
        every, last = (60 if self.test else 300), time.time()
        while not self.stop:
            try:
                out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
                                     capture_output=True, text=True, timeout=20).stdout.strip().splitlines()
                self.util.append([round(time.time() - T0)] + [int(x) for l in out for x in l.split(",")] + [round(os.getloadavg()[0], 1)])
            except Exception:
                pass
            if time.time() - last > every:
                last = time.time()
                recent = [u for u in self.util if u[0] > last - T0 - every]
                busy = " / ".join(f"{sum(u[1 + 2 * g] for u in recent) / max(len(recent), 1):.0f}%" for g in range(2)) if recent and len(recent[0]) > 4 else "?"
                done, wait = len(self.chunks(state="done")), len(self.chunks())
                left = sum(self.left(m) for m in LLMS)
                routers = len(glob.glob(os.path.join(self.work, "router", "out", "*.npz")))
                log(f"GPU busy {busy} | LLM chunks {done} done, {wait} waiting (about {left / 120:.0f} min for two GPUs) | routers {routers} done")
            time.sleep(5)

    # ------------------------------------------------------------------ main
    def go(self):
        log(f"run {self.a.run}, mode {self.a.mode}, output {self.work}")
        os.environ.update(HF_HUB_DISABLE_PROGRESS_BARS="1", HF_DATASETS_DISABLE_PROGRESS_BARS="1", PYTHONIOENCODING="utf-8")
        self.load_have()
        self.failed, self.downloaded = None, set()
        threads = [threading.Thread(target=f, daemon=True) for f in (self.download, self.monitor)]
        for t in threads:
            t.start()
        for task in self.tasks:
            self.questions[task] = prepare(task, self.a.mode, self.work, self.a.test_n)
            if self.a.reuse:
                self.reuse(task)
            self.plan_answers(task)
        write_json({"run": self.a.run, "mode": self.a.mode, "tasks": self.tasks, "seeds": 1 if self.test else self.a.seeds,
                    "redo": self.a.redo if self.a.reuse else ""}, os.path.join(self.work, "run.json"))
        threading.Thread(target=self.extract_all, args=(self.side,), daemon=True).start()
        slots = [threading.Thread(target=self.slot, args=(g,)) for g in range(self.a.gpus)]
        for s in slots:
            s.start()
        for s in slots:
            s.join()
        self.stop = True
        write_json(self.util, os.path.join(self.work, "gpu_usage.json"))
        log("GPU work finished, writing the report")
        rc = subprocess.run([sys.executable, "-u", "scripts/upgrade_report.py", "--work", self.work], cwd=ROOT).returncode
        log(f"total {(time.time() - T0) / 60:.0f} min" + (f" | stopped early: {self.failed}" if self.failed else ""))
        if rc or self.failed:
            sys.exit(1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True, choices=sorted(RUNS))
    p.add_argument("--mode", required=True, choices=["TEST", "FULL"])
    p.add_argument("--work", default="", help="Output folder. Default: /kaggle/working/<run>")
    p.add_argument("--graphs", default="/tmp/graphs", help="Embedded graphs are large and are not kept")
    p.add_argument("--hours", type=float, default=10.5)
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--gpus", type=int, default=2)
    p.add_argument("--trainers", type=int, default=2, help="Router training processes per GPU")
    p.add_argument("--reuse", nargs="*", default=[], help="Folders with the output of finished runs whose answers are taken over")
    p.add_argument("--redo", default=REASON, help="With --reuse: the kind of answers that is asked again, or none")
    p.add_argument("--test_n", type=int, default=4, help="Questions of a TEST run, the longest passages come on top")
    a = p.parse_args()
    a.work = a.work or f"/kaggle/working/{a.run}"
    os.chdir(ROOT)
    Run(a).go()
