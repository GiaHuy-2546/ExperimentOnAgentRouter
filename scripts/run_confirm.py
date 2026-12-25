# -*- coding: utf-8 -*-
"""
The old system on the confirmation set, on a Kaggle T4 x2 session. The plan calls these runs Cũ 1, 2a, 2b and 4.

    python scripts/run_confirm.py --part 1 --mode FULL

Prompts, engine, readings and entity extraction are those of `run_upgrade.py`, only the questions are new. The output is
what the original router and the new system both need later: the answers of the 24 agents, the written-reasoning answers,
the entities, and the 24 entity selections of every question. Routers are trained once all parts are in.

Nothing is scored here. The confirmation set is opened after the new system is fixed, so this script only counts what it
produced and never compares an answer with the gold answer.

Every run starts with a gate: a few questions of the current set go through the same path, and must give the answers that
were saved earlier. `--mode TEST` stops after the gate.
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
from types import SimpleNamespace

HERE = os.path.abspath(os.path.dirname(__file__))
sys.path.insert(0, HERE)

import run_upgrade as base
from run_upgrade import ROOT, TASKS, Run, log, write_json

from agentrouter_train.batch_prompts import BASE_LLMS, LLMS, REASON, SETTINGS, agent_id
from agentrouter_train.evidence import build_views
from agentrouter_train.text_utils import canon_for_match, normalize_space

# part: datasets, split (None = all of the list), hours expected for two T4 from the seconds per call of the earlier runs
PARTS = {"1": (("hotpotqa",), None, 4.8), "2a": (("vimqa",), "test", 4.5), "2b": (("vimqa",), "validation", 4.3),
         "4": (("newsqa", "viquad"), None, 4.9)}
VIEW = {"hotpotqa": "graph", "vimqa": "graph", "newsqa": "full", "viquad": "cut"}   # ViQuAD passages are never cut, they are short
LINK_AGENTS = [agent_id(b, s) for b in BASE_LLMS for s in SETTINGS]
TASKS["vimqa"] = dict(TASKS["vimqa"], llms=BASE_LLMS)        # Arcee-VyLinh is not part of the baselines

# The versions every earlier answer was made with.
REVISIONS = {
    "Qwen/Qwen2.5-3B-Instruct": "aa8e72537993ba99e69dfaafa59ed015b17504d1",
    "unsloth/Llama-3.2-3B-Instruct": "006f5dcd1393c3add266de40994ba96225e9689d",
    "microsoft/Phi-3.5-mini-instruct": "2fe192450127e6a83f7441aef6e3ca586c338b77",
    "unsloth/gemma-2-2b-it": "457f2e15bf550c227ce6ad86e2ec108d3e42c106",
}
SAME_ANSWERS, SAME_ENTITIES, BAD_FORMAT = 0.70, 0.80, 0.05    # at temperature 0.3 a rerun gives the same text for 93.5% of the short HotpotQA
                                                             # answers but only 74% of the long ViQuAD ones; at most 3% were malformed


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def md5(text, n=12):
    return hashlib.md5(text.encode("utf-8")).hexdigest()[:n]


def check_versions():
    from huggingface_hub import HfApi
    for repo, sha in REVISIONS.items():
        now = HfApi().model_info(repo).sha
        if now != sha:
            sys.exit(f"{repo} trên Hugging Face đã đổi sang bản {now[:8]}, các run trước dùng {sha[:8]}. Dừng lại và báo chủ dự án")


# --------------------------------------------------------------------------------------------------
# Questions
# --------------------------------------------------------------------------------------------------
def load_confirm(task, split=None):
    """The questions listed in `confirm_questions.json`, in the record format of `run_upgrade.prepare`."""
    from graph_build.dataloaders import load_data_samples
    listed = [(n, r) for n, r in enumerate(read_json(os.path.join(HERE, "confirm_questions.json"))[task]) if split in (None, r[0])]
    rows = {}
    for sp in sorted({r[0] for _, r in listed}):
        rows.update({(sp, x["orig_idx"]): x for x in load_data_samples(task, split=sp, max_samples=10 ** 9)})
    out, moved = [], 0
    for n, (sp, row, qid, reading, saved) in listed:
        x = rows.get((sp, row))
        question = normalize_space(x["question"]) if x else ""
        if md5(question) != qid:
            sys.exit(f"{task}: dòng {row} của phần {sp} không còn là câu hỏi đã chọn. Bộ dữ liệu đã đổi, dừng lại và báo chủ dự án")
        views = build_views(question, x["context"], TASKS[task]["budget"], [VIEW[task]])
        moved += md5(views[VIEW[task]], 6) != reading
        out.append({"qid": qid, "id": 100001 + n, "split": sp, "row": row, "question": question, "gold": normalize_space(x["answer"]),
                    "context": x["context"], "qtype": x.get("qtype", ""), "chars": len(normalize_space(x["context"])),
                    "group": md5(normalize_space(x["context"])), "views": views, "saved": saved})
    log(f"{task}: {len(out)} questions, {len(out) - moved} read exactly the planned text")
    if moved > 0.005 * len(out):
        sys.exit(f"{task}: {moved} câu đọc khác đoạn văn đã chốt, nên không so được với các run trước. Dừng lại và báo chủ dự án")
    out.sort(key=lambda q: (q["group"], q["qid"]))           # questions on one passage stay next to each other
    return out


def load_gate(task, work):
    known = read_json(os.path.join(HERE, "confirm_gate.json"))[task]["questions"]
    return [dict(q, saved=0) for q in base.prepare(task, "FULL", work, 0) if q["qid"] in known]


# --------------------------------------------------------------------------------------------------
class Confirm(Run):
    """The scheduler of `run_upgrade.py`, without graphs, routers and scores."""

    def __init__(self, args, work, gate):
        super().__init__(SimpleNamespace(run="hotpotqa", work=work, mode="TEST" if gate else "FULL", gpus=args.gpus, hours=args.hours))
        self.gate, self.part, self.start = gate, args.part, time.time()
        self.tasks, self.split, self.expect = PARTS[args.part]
        self.todo_build, self.table_done = [], set(self.tasks)
        self.end_llm = base.T0 + args.hours * 3600 - 600     # nothing but counting is left after the last answer
        self.have = set()

    # ------------------------------------------------------------------ what to ask
    def ask(self, task):
        """Questions without direct answers yet. An earlier run already has them for part of HotpotQA."""
        return [q["qid"] for q in self.questions[task] if not q["saved"]]

    def plan_answers(self, task):
        view, new = VIEW[task], self.ask(task)
        for llm in BASE_LLMS:
            self.add_chunks(task, "direct", llm, view, SETTINGS[:1], 10, new)
            self.add_chunks(task, REASON, llm, view, (REASON,), 14)
            self.add_chunks(task, "direct", llm, view, SETTINGS[1:], 20, new)
        if task == "newsqa":
            self.add_chunks(task, "qtype", "qwen2p5_3b", "context", ("qtype",), 6)

    def expected(self, task):
        """Every (kind, llm, setting, view, question) this part must have in the end."""
        view, new, every = VIEW[task], self.ask(task), [q["qid"] for q in self.questions[task]]
        need = {("direct", b, s, view, q) for b in BASE_LLMS for s in SETTINGS for q in new}
        need |= {(REASON, b, REASON, view, q) for b in BASE_LLMS for q in every}
        need |= {("links", "qwen2p5_3b", a, "original", q) for a in LINK_AGENTS for q in new}
        if task == "newsqa":
            need |= {("qtype", "qwen2p5_3b", "qtype", "context", q) for q in every}
        return need

    def job_extract(self, task, gpu):
        try:
            folder, new = os.path.join(self.work, task), self.ask(task)
            done = [os.path.join(folder, f) for f in ("extract.json", "link_inputs.json")]
            if not (all(map(os.path.exists, done)) and set(new) <= set(read_json(done[0]))):
                side = os.path.join(self.work, "extract_work")
                write_json([q for q in self.questions[task] if not q["saved"]], os.path.join(side, task, "questions.json"))
                rc, sec = self.sh(f"extract_{task}", ["scripts/graph_stage.py", "extract", "--work", side, "--task", task,
                                                      "--lang", TASKS[task]["lang"], "--links", 1], gpu)
                if rc:
                    raise RuntimeError(f"entity extraction of {task} failed, see logs/extract_{task}.log")
                for path in done:
                    shutil.move(os.path.join(side, task, os.path.basename(path)), path)
                log(f"{task}: entities extracted on GPU {gpu} in {sec:.0f}s")
            with self.lock:
                self.add_chunks(task, "links", "qwen2p5_3b", "original", LINK_AGENTS, 4, new)
        except Exception as e:                               # the scheduler waits for this thread, so it must always come back
            log(f"{type(e).__name__}: {e}")
            self.failed = str(e)

    def resume(self):
        """Take over what an interrupted session of the same part produced, when its output is attached to the notebook."""
        name = os.path.basename(self.work)
        for k, info in enumerate(sorted(glob.glob(f"/kaggle/input/**/{name}/run.json", recursive=True))):
            old, n = os.path.dirname(info), 0
            with open(os.path.join(self.work, "answers", f"resumed_{k}.jsonl"), "w", encoding="utf-8") as out:
                for path in sorted(glob.glob(os.path.join(old, "answers", "*.jsonl"))):
                    with open(path, encoding="utf-8") as f:
                        for line in f:
                            out.write(line)
                            n += 1
            for task in self.tasks:
                for f in ("extract.json", "link_inputs.json"):
                    src = os.path.join(old, task, f)
                    if os.path.exists(src):
                        os.makedirs(os.path.join(self.work, task), exist_ok=True)
                        shutil.copy(src, os.path.join(self.work, task, f))
            log(f"{n} answers taken over from {old}")

    # ------------------------------------------------------------------ run
    def pace(self):
        time.sleep(2400)
        hours = (time.time() - self.start + sum(self.left(m) for m in BASE_LLMS) / 2) / 3600
        log(f"this part will take about {hours:.1f} h, {self.expect} h were expected"
            + (" | CHẬM hơn 1,5 lần ước lượng, nhắn chủ dự án nhưng cứ để chạy" if hours > 1.5 * self.expect else ""))

    def go(self):
        log(f"{'gate' if self.gate else 'part ' + self.part}, output {self.work}")
        os.environ.update(HF_HUB_DISABLE_PROGRESS_BARS="1", HF_DATASETS_DISABLE_PROGRESS_BARS="1", PYTHONIOENCODING="utf-8")
        self.load_have()
        self.failed, self.downloaded = None, set()
        for f in (self.download, self.monitor) + (() if self.gate else (self.pace,)):
            threading.Thread(target=f, daemon=True).start()
        for task in self.tasks:
            self.questions[task] = load_gate(task, self.work) if self.gate else load_confirm(task, self.split)
            write_json(self.questions[task], os.path.join(self.work, task, "questions.json"))
            self.plan_answers(task)
        write_json({"run": os.path.basename(self.work), "part": self.part, "mode": self.a.mode, "tasks": self.tasks, "revisions": REVISIONS,
                    "code": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()},
                   os.path.join(self.work, "run.json"))
        threading.Thread(target=self.extract_all, args=(self.side,), daemon=True).start()
        slots = [threading.Thread(target=self.slot, args=(g,)) for g in range(self.a.gpus)]
        for s in slots:
            s.start()
        for s in slots:
            s.join()
        self.stop = True
        write_json(self.util, os.path.join(self.work, "gpu_usage.json"))
        shutil.rmtree(os.path.join(self.work, "extract_work"), ignore_errors=True)

    # ------------------------------------------------------------------ count, never score
    def answers(self):
        got = {}
        for path in sorted(glob.glob(os.path.join(self.work, "answers", "*.jsonl"))):
            with open(path, encoding="utf-8") as f:
                for line in f:
                    r = json.loads(line)
                    got[r["task"], r["kind"], r["llm"], r["set"], r["view"], r["qid"]] = r
        return got

    def count(self):
        """(complete, Markdown table, answers): how much of the expected output is there."""
        names = {"direct": "Đáp án thẳng, 24 agent", REASON: "Đáp án suy luận, 4 agent", "links": "Lần chọn cạnh KG", "qtype": "Loại câu hỏi"}
        got, lines, missing = self.answers(), ["| Bộ | Loại | Cần | Có | |", "| :-- | :-- | --: | --: | :-- |"], 0
        for task in self.tasks:
            need = defaultdict(set)
            for k in self.expected(task):
                need[k[0]].add(k)
            path = os.path.join(self.work, task, "extract.json")
            have = {kind: sum((task,) + k in got for k in keys) for kind, keys in need.items()}
            rows = [(names[kind], len(need[kind]), have[kind]) for kind in names if kind in need]
            rows.append(("Bộ thực thể", len(self.ask(task)), len(set(self.ask(task)) & set(read_json(path))) if os.path.exists(path) else 0))
            for what, want, there in rows:
                missing += want - there
                a, b = (f"{x:,}".replace(",", ".") for x in (want, there))
                lines.append(f"| {task} | {what} | {a} | {b} | {'đủ' if there == want else '**THIẾU**'} |")
        return missing == 0, "\n".join(lines), got

    def judge(self):
        """The gate: is everything there, well formed, and the same as in the earlier runs?"""
        complete, table, got = self.count()
        same, total, bad, entities, sets, same_prompt, prompts = 0, 0, 0, 0, 0, 0, 0
        for task in self.tasks:
            known = read_json(os.path.join(HERE, "confirm_gate.json"))[task]
            for n, qid in enumerate(known["questions"]):
                for key, text in known["answers"].items():
                    llm, setting = key.split("/")
                    r = got.get((task, REASON if setting == REASON else "direct", llm, setting, VIEW[task], qid))
                    if r is not None:
                        total += 1
                        same += md5(canon_for_match(r["ans"]), 6) == text[6 * n:6 * n + 6]
                        bad += "cut_off" in r or r["ans"] == "No answer"
                        if "prompt_tokens" in known:            # the input is not random, so its length must match exactly
                            prompts += 1
                            same_prompt += r.get("pt") == int(known["prompt_tokens"][key].split()[n])
            path = os.path.join(self.work, task, "extract.json")
            found = read_json(path) if os.path.exists(path) else {}
            for qid, want in zip(known["questions"], known["entities"]):
                sets += 1
                # Relation nodes are left out: the extractor takes the first verb of an unordered set, so their names vary between runs.
                real = [normalize_space(e["id"]) for e in found.get(qid, [[]])[0] if e.get("type") != "REL"]
                entities += md5("\n".join(sorted(real))) == want
        checks = [("Đủ dòng", complete, "xem bảng dưới"),
                  ("Đáp án giống bản đã lưu", total and same >= SAME_ANSWERS * total, f"{same}/{total}, cần ít nhất {SAME_ANSWERS:.0%}"),
                  ("Đáp án hỏng định dạng", total and bad <= BAD_FORMAT * total, f"{bad}/{total}, cho phép tối đa {BAD_FORMAT:.0%}"),
                  ("Bộ thực thể giống bản đã lưu", entities >= SAME_ENTITIES * sets, f"{entities}/{sets}, cần ít nhất {SAME_ENTITIES:.0%}")]
        if prompts:
            checks.insert(1, ("Độ dài đầu vào giống bản đã lưu", same_prompt == prompts, f"{same_prompt}/{prompts}, phải khớp hết"))
        ok = all(c[1] for c in checks)
        for what, passed, note in checks:
            log(f"gate | {'ĐẠT ' if passed else 'HỎNG'} | {what}: {note}")
        text = "\n".join(["| Kiểm tra | Kết quả | Chi tiết |", "| :-- | :-- | :-- |"] + [f"| {a} | {'đạt' if b else '**HỎNG**'} | {c} |" for a, b, c in checks])
        return ok, text + "\n\n" + table

    def seconds(self):
        by = Counter()
        path = os.path.join(self.work, "llm_timing.jsonl")
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                for r in map(json.loads, f):
                    by[r["llm"]] += r["sec"]
        return ", ".join(f"{llm} {s / 3600:.1f} giờ" for llm, s in by.most_common())


def report(work, text):
    path = os.path.join(work, "report.md")
    os.makedirs(work, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text + "\n")
    log(f"report written to {path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--part", required=True, choices=sorted(PARTS))
    p.add_argument("--mode", required=True, choices=["TEST", "FULL"])
    p.add_argument("--work", default="", help="Output folder. Default: /kaggle/working/cu_<part>")
    p.add_argument("--hours", type=float, default=11.0, help="No new LLM work is started ten minutes before this")
    p.add_argument("--gpus", type=int, default=2)
    a = p.parse_args()
    work = os.path.abspath(a.work or f"/kaggle/working/cu_{a.part}")
    os.chdir(ROOT)
    check_versions()

    gate = Confirm(a, os.path.join(work, "gate"), gate=True)
    gate.go()
    ok, gate_text = gate.judge()
    title = f"# Cũ {a.part}: {', '.join(PARTS[a.part][0])} ({a.mode})\n\n"
    if not ok or a.mode == "TEST":
        log("CỔNG KIỂM TRA: " + ("ĐẠT" if ok else "HỎNG, dừng lại. Gửi log này cho chủ dự án, đừng chạy lại"))
        report(work, title + f"Bước tự kiểm tra: **{'đạt' if ok else 'HỎNG, chưa chạy phần chính'}**\n\n{gate_text}")
        sys.exit(0 if ok else 1)
    log("CỔNG KIỂM TRA: ĐẠT, bắt đầu chạy phần chính. Từ đây có thể tắt máy")

    run = Confirm(a, work, gate=False)
    run.resume()
    run.go()
    complete, table, _ = run.count()
    verdict = "ĐỦ output, không cần chạy lại" if complete else \
        "THIẾU output. Gắn output của lần chạy này vào Input (Add Input → Notebook Output) rồi chạy lại notebook, máy chỉ làm phần thiếu"
    hours = (time.time() - base.T0) / 3600
    write_json({"complete": complete, "hours": round(hours, 2), "failed": run.failed}, os.path.join(work, "check.json"))
    report(work, title + f"**{verdict}.** Phiên này chạy {hours:.1f} giờ.\n\n{table}\n\nThời gian LLM trên một GPU: {run.seconds()}.\n\n"
           f"Chưa chấm điểm nào: tập test chỉ mở sau khi đã chốt hệ thống mới.\n\n## Bước tự kiểm tra\n\n{gate_text}")
    log(f"{verdict} | total {hours:.1f} h" + (f" | {run.failed}" if run.failed else ""))
    sys.exit(0 if complete else 1)


if __name__ == "__main__":
    main()
