# -*- coding: utf-8 -*-
"""
Runner for Đợt 0 (evidence diagnostics) + Mới 1 (new 2-agent exchange system on the validation set).

    python upgrades/two_agent/scripts/run_moi1.py --mode TEST --data_dir /kaggle/input/<private_dataset>
    python upgrades/two_agent/scripts/run_moi1.py --mode FULL --data_dir /kaggle/input/<private_dataset>

Branches executed on GPU (all at temperature=0.0, single unified Round-2 prompt template):
  - C: exchange, answers only (disagreeing questions, 2 calls each)
  - D: exchange + 2 TF-IDF evidence sentences per answer (disagreeing questions, 2 calls each)
  - E: exchange + 2 Entity-KG evidence sentences per answer, TF-IDF fallback (disagreeing questions, 2 calls each)
  - F: self-review without peer answer or evidence (disagreeing questions, 2 calls each)
  - G: strongest single agent revising its own answer with KG evidence (all questions, 1 call each)
  - Optional HotpotQA Pair #2 (Decision 11): C, D, E on `qwen2p5_3b/reason + phi3p5_mini/reason`.

Outputs under `--work` (default `/kaggle/working/moi_1`):
  - `evidence_diagnostics.json` (Đợt 0 overlap/link/path/fallback/gold-recall stats)
  - `answers/*.jsonl` (atomic resumable Round-2 records)
  - `run.json`, `report.md`
  - `eval_summary.json`, `eval_report.md` (written automatically at end of complete FULL run)
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import threading
import time
import zipfile
from collections import Counter, defaultdict

HERE = os.path.abspath(os.path.dirname(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", "improved"))       # the shared code; its programs run from there
sys.path[:0] = [HERE, os.path.join(HERE, ".."), ROOT, os.path.join(ROOT, "scripts")]

import torch

from two_agent_lib.debate_config import (
    BAD_FORMAT_THRESHOLD,
    EVIDENCE_TOP_K,
    EXCHANGE_BRANCHES,
    LANG,
    LOCKED_PAIRS,
    MAIN_TASKS,
    ORDER,
    OVERLAP_STOP_THRESHOLD,
    PAIR2,
    PAIR2_BRANCHES,
    SINGLE_G_AGENT,
    VIEW,
    answers_agree,
    kind_of_setting,
)
from two_agent_lib.debate_evidence import (
    TfidfSentenceIndex,
    diagnose_evidence_overlap,
    select_kg_evidence,
    split_sentences,
)
from run_upgrade import GUESS, KIND_FACTOR, TASKS, T0, log, write_json

try:
    from upgrade_report import Answers, read_json
except ModuleNotFoundError as _e:
    if _e.name != "torch_geometric":
        raise
    from agentrouter_train.batch_prompts import normalize_vi_yes_no

    def read_json(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)

    class Answers:  # CPU-only mirror of upgrade_report.Answers when torch_geometric is absent
        def __init__(self, work, task, cfg):
            self.task, self.cfg = task, cfg
            self.questions = read_json(os.path.join(work, task, "questions.json"))
            out = defaultdict(dict)
            for path in sorted(glob.glob(os.path.join(work, "answers", "*.jsonl"))):
                with open(path, encoding="utf-8") as f:
                    for line in f:
                        r = json.loads(line)
                        if r["task"] == task and "ans" in r:
                            out[(r["view"], r["llm"], r["set"])][r["qid"]] = r
            self.data = out
            self.gold = [self.clean(q["gold"], q) for q in self.questions]
            self.groups = [q["group"] for q in self.questions]

        def clean(self, ans, q):
            return normalize_vi_yes_no(ans, q["question"]) if self.task == "vimqa" else ans

        def record(self, view, llm, setting, q):
            r = self.data.get((view, llm, setting), {}).get(q["qid"])
            if r is None and self.task == "newsqa" and view == "full" and q["chars"] <= self.cfg["budget"]:
                r = self.data.get(("cut", llm, setting), {}).get(q["qid"])
            return r

        def column(self, view, llm, setting, clean=True):
            rec = [self.record(view, llm, setting, q) for q in self.questions]
            return [("" if r is None else self.clean(r["ans"], q) if clean else r["ans"]) for r, q in zip(rec, self.questions)]

CHUNK_SIZE = 160
REC_KEY = lambda r: (r["task"], r["pair_id"], r["branch"], r["agent_idx"], r["qid"])


def locate_task_dirs(data_dir: str, tasks):
    """Find the frozen validation folder holding `<task>/questions.json` and `answers/*.jsonl`."""
    roots = [data_dir] if data_dir else sorted(glob.glob("/kaggle/input/*"))
    found = {}
    for task in tasks:
        matches = []
        for root in roots:
            if not root or not os.path.exists(root):
                continue
            for p in glob.glob(os.path.join(root, "**", task, "questions.json"), recursive=True):
                parent = os.path.dirname(os.path.dirname(p))
                if os.path.isdir(os.path.join(parent, "answers")):
                    # Prefer `validation/` folders over `hotpotqa_1700` confirmation cache
                    norm = parent.replace("\\", "/")
                    if "hotpotqa_1700" in norm or "cu_" in norm:
                        continue
                    matches.append((0 if "/validation/" in norm else 1, parent))
        if not matches:
            sys.exit(f"Không tìm thấy dữ liệu validation cho bộ '{task}' trong {roots}. Kiểm tra --data_dir.")
        matches.sort()
        found[task] = matches[0][1]
    return found


def load_resumed(work: str, include_kaggle_input: bool = True, kaggle_input_root: str = "/kaggle/input"):
    """Load already-finished Round-2 answers from Kaggle inputs (loose folders or .zip archives) and local work folder."""
    got = {}
    base_name = os.path.basename(work)
    old = glob.glob(f"{kaggle_input_root}/**/{base_name}/answers/*.jsonl", recursive=True) if include_kaggle_input else []
    zips = glob.glob(f"{kaggle_input_root}/**/{base_name}_*.zip", recursive=True) if include_kaggle_input else []
    local = sorted(glob.glob(os.path.join(work, "answers", "*.jsonl")))

    def _ingest_lines(lines):
        for line in lines:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            got[REC_KEY(r)] = r

    for zp in sorted(zips):
        try:
            with zipfile.ZipFile(zp, "r") as zf:
                for name in sorted(zf.namelist()):
                    norm = name.replace("\\", "/")
                    fname = os.path.basename(norm)
                    if not norm.endswith(".jsonl") or fname.startswith(".tmp_"):
                        continue
                    if norm.startswith("answers/") or "/answers/" in norm:
                        with zf.open(name) as f:
                            _ingest_lines(line.decode("utf-8") for line in f)
        except zipfile.BadZipFile:
            log(f"WARNING: skipping corrupted resume zip {zp}")

    for path in sorted(old) + local:
        if os.path.basename(path).startswith(".tmp_"):
            continue
        with open(path, encoding="utf-8") as f:
            _ingest_lines(f)
    return got, bool(old or zips)


def _gpu_info():
    if not torch.cuda.is_available():
        return {"gpu_name": "cpu", "gpu_count": 0}
    names = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    return {"gpu_name": ", ".join(sorted(set(names))), "gpu_count": len(names)}


def build_task_requests(task, task_dir, include_pair2=True, mode="FULL", test_n=20, gold_evidence_map=None):
    """
    Build all Round-2 request records for one dataset using frozen Round-1 answers (`upgrade_report.Answers`).
    Returns `(requests, expected_keys, diag)`.
    """
    ans_obj = Answers(task_dir, task, TASKS[task])
    view = VIEW[task]
    lang = LANG[task]
    extract_path = os.path.join(task_dir, task, "extract.json")
    extract_map = read_json(extract_path) if os.path.exists(extract_path) else {}

    questions = ans_obj.questions
    pairs_to_run = [("pair1", LOCKED_PAIRS[task], EXCHANGE_BRANCHES)]
    if include_pair2 and task in PAIR2:
        pairs_to_run.append(("pair2", PAIR2[task], PAIR2_BRANCHES))

    # Đợt 0 diagnostic uses primary locked pair
    p1 = LOCKED_PAIRS[task]
    col1_p1 = ans_obj.column(view, *p1[0])
    col2_p1 = ans_obj.column(view, *p1[1])
    diag = diagnose_evidence_overlap(
        questions, col1_p1, col2_p1, extract_map, task=task, gold_evidence_map=gold_evidence_map, k=EVIDENCE_TOP_K
    )

    requests = []
    expected = set()
    # Precompute per-question sentences and TF-IDF index lazily when needed
    sent_cache = {}
    tf_cache = {}
    kg_cache = {}

    def _ev(q, ans_str):
        qid = q["qid"]
        if qid not in sent_cache:
            sent_cache[qid] = split_sentences(q["views"][view])
            tf_cache[qid] = TfidfSentenceIndex(q["question"], sent_cache[qid])
        sents = sent_cache[qid]
        tf_idx = tf_cache[qid]
        tf_res = tf_idx.select(ans_str, k=EVIDENCE_TOP_K)
        ck = (qid, ans_str)
        if ck not in kg_cache:
            kg_cache[ck] = select_kg_evidence(
                q["question"], ans_str, sents, extract_map.get(qid), tfidf_index=tf_idx, k=EVIDENCE_TOP_K, task=task
            )
        return tf_res, kg_cache[ck]

    for pair_id, pair, branches in pairs_to_run:
        (llm0, set0), (llm1, set1) = pair
        c0 = ans_obj.column(view, llm0, set0)
        c1 = ans_obj.column(view, llm1, set1)
        disagree_indices = [
            i for i, q in enumerate(questions) if not answers_agree(c0[i], c1[i], task, q["question"])
        ]
        if mode == "TEST":
            disagree_indices = disagree_indices[: max(1, int(test_n))]

        for i in disagree_indices:
            q = questions[i]
            ctx = q["views"][view]
            a0, a1 = c0[i], c1[i]
            tf0, kg0 = _ev(q, a0)
            tf1, kg1 = _ev(q, a1)
            sides = (
                (0, llm0, set0, a0, a1, tf0, tf1, kg0, kg1),
                (1, llm1, set1, a1, a0, tf1, tf0, kg1, kg0),
            )
            for branch in branches:
                for agent_idx, llm, setting, self_a, peer_a, self_tf, peer_tf, self_kg, peer_kg in sides:
                    kind = kind_of_setting(setting)
                    key = (task, pair_id, branch, agent_idx, q["qid"])
                    expected.add(key)
                    if branch == "C":
                        ev_s, ev_p = [], []
                        kg_ls = kg_us = kg_lp = kg_up = None
                        p_ans = peer_a
                    elif branch == "D":
                        ev_s, ev_p = self_tf["sentences"], peer_tf["sentences"]
                        kg_ls = kg_us = kg_lp = kg_up = False
                        p_ans = peer_a
                    elif branch == "E":
                        ev_s, ev_p = self_kg["sentences"], peer_kg["sentences"]
                        kg_ls, kg_us = bool(self_kg["kg_linked"]), bool(self_kg["kg_used"])
                        kg_lp, kg_up = bool(peer_kg["kg_linked"]), bool(peer_kg["kg_used"])
                        p_ans = peer_a
                    elif branch == "F":
                        ev_s, ev_p = [], []
                        kg_ls = kg_us = kg_lp = kg_up = None
                        p_ans = None
                    else:
                        raise ValueError(f"Unknown branch: {branch}")

                    requests.append({
                        "task": task,
                        "lang": lang,
                        "qid": q["qid"],
                        "group": q["group"],
                        "question": q["question"],
                        "context": ctx,
                        "pair_id": pair_id,
                        "branch": branch,
                        "agent_idx": agent_idx,
                        "llm": llm,
                        "set": setting,
                        "view": view,
                        "kind": kind,
                        "round1_ans": self_a,
                        "peer_ans": p_ans,
                        "evidence_self": ev_s,
                        "evidence_peer": ev_p,
                        "kg_linked_self": kg_ls,
                        "kg_used_self": kg_us,
                        "kg_linked_peer": kg_lp,
                        "kg_used_peer": kg_up,
                    })

    # Branch G: single strongest agent revising its own answer with KG evidence (all questions)
    g_llm, g_set = SINGLE_G_AGENT[task]
    g_col = ans_obj.column(view, g_llm, g_set)
    g_kind = kind_of_setting(g_set)
    g_indices = list(range(len(questions)))
    if mode == "TEST":
        g_indices = g_indices[: max(1, int(test_n))]
    for i in g_indices:
        q = questions[i]
        self_a = g_col[i]
        _, self_kg = _ev(q, self_a)
        key = (task, "single", "G", 0, q["qid"])
        expected.add(key)
        requests.append({
            "task": task,
            "lang": lang,
            "qid": q["qid"],
            "group": q["group"],
            "question": q["question"],
            "context": q["views"][view],
            "pair_id": "single",
            "branch": "G",
            "agent_idx": 0,
            "llm": g_llm,
            "set": g_set,
            "view": view,
            "kind": g_kind,
            "round1_ans": self_a,
            "peer_ans": None,
            "evidence_self": self_kg["sentences"],
            "evidence_peer": [],
            "kg_linked_self": bool(self_kg["kg_linked"]),
            "kg_used_self": bool(self_kg["kg_used"]),
            "kg_linked_peer": None,
            "kg_used_peer": None,
        })

    return requests, expected, diag


def plan_chunks(work: str, requests, have_keys):
    """Group missing Round-2 requests into atomic chunk JSON files under `<work>/jobs/<llm>/`."""
    jobs_dir = os.path.join(work, "jobs")
    if os.path.isdir(jobs_dir):
        for p in glob.glob(os.path.join(jobs_dir, "*", "*.json")):
            os.remove(p)

    grouped = defaultdict(list)
    skipped = 0
    for req in requests:
        if REC_KEY(req) in have_keys:
            skipped += 1
            continue
        # Combine branches C/D/E/F/G of the same (llm, task, kind) so BatchEngine shares passage prefixes.
        grouped[(req["llm"], req["task"], req["kind"], req["lang"])].append(req)

    counts = Counter()
    for (llm, task, kind, lang), items in sorted(grouped.items()):
        # Sort by passage group & qid so KV prefix sharing works optimally across branches inside BatchEngine.
        items.sort(key=lambda x: (x["group"], x["qid"], x["pair_id"], x["branch"], x["agent_idx"]))
        rate = GUESS.get(llm, 0.45) * KIND_FACTOR.get(kind, 1.0) * (2.2 if lang == "vi" and llm == "phi3p5_mini" else 1.3 if lang == "vi" else 1.0)
        os.makedirs(os.path.join(jobs_dir, llm), exist_ok=True)
        for n, k in enumerate(range(0, len(items), CHUNK_SIZE)):
            part = items[k:k + CHUNK_SIZE]
            name = f"{task}_{kind}_{n:03d}"
            write_json(
                {
                    "llm": llm,
                    "task": task,
                    "kind": kind,
                    "branch": "mixed",
                    "pair_id": "mixed",
                    "lang": lang,
                    "est": round(len(part) * rate, 1),
                    "items": part,
                },
                os.path.join(jobs_dir, llm, f"{name}.json"),
            )
            counts[llm] += len(part)
    return dict(counts), skipped


def run_workers(work: str, gpus: int, hours: float):
    """Dynamic GPU scheduler: free GPUs always take the LLM with the most remaining estimated seconds."""
    deadline = T0 + hours * 3600 - 300
    lock = threading.Lock()
    busy = Counter()
    errors = []

    def left_est(llm):
        total = 0.0
        for path in glob.glob(os.path.join(work, "jobs", llm, "*.json")):
            try:
                total += float(read_json(path).get("est", 0.0))
            except Exception:
                pass
        return total

    def pick_llm():
        llms = sorted(os.path.basename(p) for p in glob.glob(os.path.join(work, "jobs", "*")) if os.path.isdir(p))
        cands = []
        for llm in llms:
            if glob.glob(os.path.join(work, "jobs", llm, "*.json")):
                cands.append((left_est(llm) / (busy[llm] + 1), llm))
        if not cands:
            return None
        return max(cands)[1]

    def slot(gpu):
        while time.time() < deadline:
            with lock:
                llm = pick_llm()
                if llm is None:
                    return
                busy[llm] += 1
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONIOENCODING="utf-8",
                       HF_HUB_DISABLE_PROGRESS_BARS="1", HF_DATASETS_DISABLE_PROGRESS_BARS="1")
            cmd = [sys.executable, "-u", os.path.join(HERE, "moi1_worker.py"),
                   "--work", work, "--llm", llm, "--gpu", str(gpu), "--deadline", str(deadline)]
            log_path = os.path.join(work, "logs", f"worker_{llm}_gpu{gpu}.log")
            os.makedirs(os.path.dirname(log_path), exist_ok=True)
            log(f"gpu{gpu}: starting moi1_worker for {llm}")
            with open(log_path, "a", encoding="utf-8") as lf:
                rc = subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT, cwd=ROOT).returncode
            with lock:
                busy[llm] -= 1
            if rc:
                msg = f"moi1_worker {llm} on gpu{gpu} exited with code {rc} (see {log_path})"
                log(msg)
                errors.append(msg)
                return

    threads = [threading.Thread(target=slot, args=(g,)) for g in range(max(1, int(gpus)))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return errors


def write_report(work: str, title: str, text: str):
    path = os.path.join(work, "report.md")
    os.makedirs(work, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(title + text + "\n")
    log(f"report written to {path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", required=True, choices=["TEST", "FULL"])
    p.add_argument("--data_dir", default="", help="Path to private frozen validation dataset")
    p.add_argument("--work", default="/kaggle/working/moi_1")
    p.add_argument("--tasks", default=",".join(ORDER))
    p.add_argument("--include_pair2", type=int, default=1, choices=[0, 1])
    p.add_argument("--gpus", type=int, default=2)
    p.add_argument("--hours", type=float, default=11.0)
    p.add_argument("--test_n", type=int, default=20)
    p.add_argument("--allow_high_overlap", action="store_true")
    p.add_argument("--plan_only", action="store_true", help="CPU-only: run Đợt 0 diagnostics & plan chunks, do not launch GPUs")
    a = p.parse_args()

    if not a.plan_only:
        from run_confirm import check_versions
        check_versions()

    work = os.path.abspath(a.work)
    os.makedirs(work, exist_ok=True)
    tasks = [t.strip() for t in a.tasks.split(",") if t.strip()]
    task_dirs = locate_task_dirs(a.data_dir, tasks)
    gpu = _gpu_info()
    have, had_kaggle = load_resumed(work, include_kaggle_input=True)
    if had_kaggle:
        log(f"{len(have)} Round-2 answers resumed from earlier sessions")

    all_requests = []
    expected_by_task = {}
    diags = {}
    for task in tasks:
        reqs, exp, diag = build_task_requests(
            task, task_dirs[task], include_pair2=bool(a.include_pair2), mode=a.mode, test_n=a.test_n
        )
        all_requests.extend(reqs)
        expected_by_task[task] = exp
        diags[task] = diag
        log(
            f"Đợt 0 | {task}: disagree={diag['n_disagree']}, same_top2={100*diag['same_top_k_rate']:.1f}%, "
            f"kg_used={100*diag['kg_used_rate']:.1f}%, exact_link={100*diag['exact_link_rate']:.1f}%, "
            f"path={100*diag['path_to_question_rate']:.1f}%, reqs={len(reqs)}"
        )
    write_json(diags, os.path.join(work, "evidence_diagnostics.json"))

    # Check Đợt 0 stop condition on main tasks
    overlap_flags = [
        f"{t}={100*diags[t]['same_top_k_rate']:.1f}%"
        for t in MAIN_TASKS if t in diags and diags[t]["same_top_k_rate"] > OVERLAP_STOP_THRESHOLD
    ]
    if overlap_flags and not a.allow_high_overlap:
        msg = f"ĐỢT 0 DỪNG: KG và TF-IDF trùng > {OVERLAP_STOP_THRESHOLD:.0%} trên {', '.join(overlap_flags)}. Kiểm tra trước khi tốn GPU."
        log(msg)
        write_report(work, f"# Mới 1 ({a.mode})\n\n", f"**{msg}**\n")
        sys.exit(2)

    planned, skipped = plan_chunks(work, all_requests, set(have))
    log(f"Planned chunks per LLM: {planned} (already had {skipped})")

    if a.plan_only:
        write_json(
            {"mode": a.mode, "plan_only": True, "tasks": tasks, "planned_by_llm": planned, "skipped": skipped, "diags": diags},
            os.path.join(work, "run.json"),
        )
        write_report(work, f"# Mới 1 ({a.mode}, plan-only)\n\n", f"Đã lập kế hoạch `{sum(planned.values())}` lệnh gọi mới (bỏ qua `{skipped}` đã có).\n")
        return

    worker_errors = run_workers(work, a.gpus, a.hours) if planned else []
    got, _ = load_resumed(work, include_kaggle_input=True)

    # Rewrite deduplicated local answers cleanly on disk
    ans_dir = os.path.join(work, "answers")
    os.makedirs(ans_dir, exist_ok=True)
    # Count completeness & format errors
    lines = ["| Bộ | Cần | Có | Lỗi định dạng | Trạng thái |", "| :-- | --: | --: | --: | :-- |"]
    total_missing = 0
    total_bad = 0
    total_have = 0
    for task in tasks:
        exp = expected_by_task[task]
        present = [got[k] for k in exp if k in got]
        bad = sum(("cut_off" in r or r.get("ans", "") == "No answer") for r in present)
        miss = len(exp) - len(present)
        total_missing += miss
        total_bad += bad
        total_have += len(present)
        lines.append(f"| {task} | {len(exp)} | {len(present)} | {bad} | {'đủ' if miss == 0 else '**THIẾU**'} |")

    bad_rate = total_bad / max(total_have, 1)
    fmt_ok = bad_rate <= BAD_FORMAT_THRESHOLD
    complete = (total_missing == 0) and (not worker_errors)
    passed = complete and fmt_ok
    hours_spent = (time.time() - T0) / 3600

    diag_lines = [
        "| Bộ | Câu bất đồng | KG=TF-IDF (%) | KG dùng được (%) | Khớp exact (%) | Có đường tới câu hỏi (%) |",
        "| :-- | --: | --: | --: | --: | --: |",
    ]
    for task in tasks:
        d = diags[task]
        diag_lines.append(
            f"| {task} | {d['n_disagree']} | {100*d['same_top_k_rate']:.1f}% | "
            f"{100*d['kg_used_rate']:.1f}% | {100*d['exact_link_rate']:.1f}% | {100*d['path_to_question_rate']:.1f}% |"
        )

    run_meta = {
        "run": "moi_1",
        "mode": a.mode,
        "tasks": tasks,
        "include_pair2": bool(a.include_pair2),
        "gpu_name": gpu["gpu_name"],
        "gpu_count": gpu["gpu_count"],
        "code": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip(),
        "complete": complete,
        "bad_format_count": total_bad,
        "bad_format_rate": round(bad_rate, 4),
        "errors": worker_errors,
        "hours": round(hours_spent, 2),
        "planned_by_llm": planned,
        "skipped": skipped,
    }
    write_json(run_meta, os.path.join(work, "run.json"))

    verdict = "ĐẠT (ĐỦ output)" if passed else (
        f"THIẾU output ({total_missing} dòng thiếu, {len(worker_errors)} lỗi worker)" if not complete
        else f"HỎNG định dạng ({total_bad}/{total_have} = {bad_rate:.1%} > {BAD_FORMAT_THRESHOLD:.0%})"
    )
    body = (
        f"**{verdict}.** GPU: `{gpu['gpu_name']}` ×{gpu['gpu_count']} | Thời gian: {hours_spent:.2f} giờ.\n\n"
        + "\n".join(lines)
        + "\n\n## Đợt 0: Chẩn đoán bằng chứng KG vs TF-IDF\n\n"
        + "\n".join(diag_lines)
        + ("\n\n## Lỗi worker\n\n" + "\n".join(f"- {e}" for e in worker_errors) if worker_errors else "")
    )
    write_report(work, f"# Mới 1: Hệ thống 2 agent trao đổi ({a.mode})\n\n", body)
    log(f"CỔNG KIỂM TRA: {verdict}" if a.mode == "TEST" else f"{verdict} | total {hours_spent:.2f} h")

    if a.mode == "FULL" and complete:
        log("Running CPU evaluation (scripts/eval_moi1.py) ...")
        eval_data_dir = a.data_dir or os.path.commonpath(list(task_dirs.values()))
        eval_cmd = [sys.executable, "-u", os.path.join(HERE, "eval_moi1.py"), "--data_dir", eval_data_dir, "--work", work, "--tasks", ",".join(tasks), "--include_pair2", str(a.include_pair2)]
        rc = subprocess.run(eval_cmd, cwd=ROOT).returncode
        if rc:
            log(f"WARNING: eval_moi1.py exited with code {rc}")
            sys.exit(rc)

    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
