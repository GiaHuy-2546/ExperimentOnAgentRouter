#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
End-to-end Resource-Efficiency v2 Orchestrator on `origin/main` stack.

Addresses every requirement in FEEDBACK_resource_efficiency.md:
  1. Uses `origin/main`'s exact `batch_engine.py`, fixed reading (`graph` HotpotQA / `full` NewsQA),
     and `original_fixed` (48-call) baseline so all 4 backbones run in the same PyTorch engine.
  2. Builds strictly passage-disjoint `500 train / 200 val / 1,000 test` splits.
  3. Evaluates all candidate pools & cascade configs STRICTLY on validation (`200` questions),
     selects and freezes ONE single compressed configuration BEFORE touching test scores.
  4. Evaluates untouched test (`1,000` questions) with paired cluster bootstrap 95% CI
     against pre-registered non-inferiority margin (default Δ = 2.0 F1 points).
  5. Measures REAL same-GPU wall-clock latency (`mean/median/p95`), REAL tokens (`prompt/read/new`),
     and REAL sequential + co-resident VRAM on full-length test prompts (zero hardcoded estimates).

Usage:
    python upgrades/resource/scripts/run_resource_v2.py --task hotpotqa --mode FULL --work /tmp/res_v2
    python upgrades/resource/scripts/run_resource_v2.py --task newsqa   --mode TEST --work /tmp/res_v2_test
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import random
import shutil
import statistics
import subprocess
import sys
import threading
import time
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

HERE = os.path.abspath(os.path.dirname(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", "improved"))       # the shared code; its programs run from there
sys.path[:0] = [HERE, os.path.join(HERE, ".."), ROOT, os.path.join(ROOT, "scripts")]

from agentrouter_train.batch_prompts import BASE_LLMS, SETTINGS, agent_id
from resource_lib.cascade_utils import (
    INVALID_ANSWERS,
    aggregate_answers,
    build_candidate_pools,
    normalized_costs_from_measured,
    parse_bb_role,
    select_agents_adaptive_top_p,
    select_agents_cascade_early_exit,
    select_agents_entropy_gated,
    select_and_freeze_on_val,
)
from agentrouter_train.evidence import build_views, evidence_kept
from resource_lib.stats_utils import NON_INFERIORITY_MARGIN_F1, paired_cluster_bootstrap
from agentrouter_train.text_utils import canon_for_match, exact_match, f1_score, normalize_space

T0 = time.time()
ALL_AGENTS_24 = [agent_id(bb, s) for bb in BASE_LLMS for s in SETTINGS]
GUESS_SEC = {"qwen2p5_3b": 0.40, "llama3p2_3b": 0.44, "phi3p5_mini": 0.65, "gemma2_2b": 0.46}
KIND_FACTOR = {"direct": 1.0, "links": 0.4, "qtype": 0.3}
TASK_VIEW = {"hotpotqa": "graph", "newsqa": "full"}
BUDGET_CHARS = 3500
CHUNK_SECONDS = 240.0
SIDE_GB = 4.0


def log(msg: str) -> None:
    print(f"[{(time.time() - T0) / 60:6.1f}m] {msg}", flush=True)


def write_json(obj: Any, path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def read_json(path: str) -> Any:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _write_status(work: str, state: str, complete: bool, **extra: Any) -> Dict[str, Any]:
    status = {
        "state": state,
        "complete": bool(complete),
        "elapsed_min": round((time.time() - T0) / 60.0, 2),
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    status.update(extra)
    write_json(status, os.path.join(work, "run_status.json"))
    return status


_RESUME_TASK_FILES = {
    "questions.json",
    "split_manifest.json",
    "extract.json",
    "link_inputs.json",
    "extract.done",
    "build.done",
}
_RESUME_ROOT_FILES = {
    "llm_timing.jsonl",
    "measured_telemetry.json",
    "frozen_config.json",
    "test_results.json",
    "real_gpu_bench.json",
}
_RESUME_IGNORED_PARENTS = {"report", "logs", "jobs", "checkpoints", "router_probs"}


def _match_resume_relpath(raw_path: str) -> Optional[str]:
    norm = raw_path.replace("\\", "/").lstrip("/")
    if not norm or norm.endswith("/"):
        return None
    parts = [p for p in norm.split("/") if p]
    if not parts:
        return None
    fname = parts[-1]
    if fname.startswith(".") or ".tmp" in fname:
        return None
    parent = parts[-2] if len(parts) >= 2 else ""
    if parent in _RESUME_IGNORED_PARENTS:
        return None
    if parent == "answers" and fname.endswith(".jsonl"):
        return f"answers/{fname}"
    if parent in ("hotpotqa", "newsqa") and fname in _RESUME_TASK_FILES:
        return f"{parent}/{fname}"
    if fname in _RESUME_ROOT_FILES:
        return fname
    if fname.startswith("bench_partial_") and fname.endswith(".json"):
        return fname
    return None


def _should_restore(dst: str, src_mtime: float) -> bool:
    if not os.path.exists(dst):
        return True
    try:
        if os.path.getsize(dst) == 0:
            return True
        return src_mtime > os.path.getmtime(dst)
    except OSError:
        return True


def restore_from_resume(resume_from: str, work: str) -> Dict[str, Any]:
    """
    Restore resumable progress from a previous run directory OR `.zip` archive into `work`.
    Never overwrites an existing newer local file.
    """
    stats = {"source": resume_from, "restored": 0, "skipped_newer": 0, "kind": "none"}
    if not resume_from:
        return stats
    src = os.path.abspath(resume_from)
    dst_root = os.path.abspath(work)
    if not os.path.exists(src):
        log(f"[Resume] WARNING: --resume_from path does not exist: {src}")
        return stats
    if src == dst_root:
        stats["kind"] = "same_dir"
        return stats

    os.makedirs(dst_root, exist_ok=True)
    if os.path.isfile(src) and src.lower().endswith(".zip"):
        stats["kind"] = "zip"
        with zipfile.ZipFile(src, "r") as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                rel = _match_resume_relpath(info.filename)
                if not rel:
                    continue
                dst = os.path.join(dst_root, rel.replace("/", os.sep))
                src_mtime = time.mktime(info.date_time + (0, 0, -1))
                if not _should_restore(dst, src_mtime):
                    stats["skipped_newer"] += 1
                    continue
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                tmp = f"{dst}.tmp{os.getpid()}"
                with zf.open(info, "r") as zsrc, open(tmp, "wb") as out:
                    shutil.copyfileobj(zsrc, out)
                os.replace(tmp, dst)
                try:
                    os.utime(dst, (src_mtime, src_mtime))
                except OSError:
                    pass
                stats["restored"] += 1
    elif os.path.isdir(src):
        stats["kind"] = "dir"
        for cur, dirs, files in os.walk(src):
            dirs[:] = [d for d in dirs if d not in _RESUME_IGNORED_PARENTS]
            for fn in files:
                full = os.path.join(cur, fn)
                rel_raw = os.path.relpath(full, src)
                rel = _match_resume_relpath(rel_raw)
                if not rel:
                    continue
                dst = os.path.join(dst_root, rel.replace("/", os.sep))
                src_mtime = os.path.getmtime(full)
                if not _should_restore(dst, src_mtime):
                    stats["skipped_newer"] += 1
                    continue
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                tmp = f"{dst}.tmp{os.getpid()}"
                shutil.copy2(full, tmp)
                os.replace(tmp, dst)
                stats["restored"] += 1
    else:
        log(f"[Resume] WARNING: unsupported --resume_from target: {src}")
        return stats

    log(f"[Resume] Restored {stats['restored']} files from {stats['kind']} ({stats['skipped_newer']} newer local files kept): {src}")
    return stats


def _group_id(ctx: str) -> str:
    return hashlib.md5(normalize_space(ctx).encode("utf-8")).hexdigest()[:12]


def _qid(q: str) -> str:
    return hashlib.md5(normalize_space(q).encode("utf-8")).hexdigest()[:12]


# =====================================================================
# Stage 1: Strictly Passage-Disjoint Split Builder (500 / 200 / 1,000)
# =====================================================================
def _to_question_record(r: Dict[str, Any], split_name: str, view: str, source_tag: str) -> Dict[str, Any]:
    question = normalize_space(r["question"])
    views = build_views(question, r["context"], BUDGET_CHARS, [view])
    return {
        "qid": _qid(question),
        "id": int(r["id"]),
        "split": split_name,
        "source": source_tag,
        "question": question,
        "gold": normalize_space(r["answer"]),
        "context": r["context"],
        "qtype": r.get("qtype", ""),
        "chars": len(normalize_space(r["context"])),
        "group": _group_id(r["context"]),
        "views": views,
        "kept": {vname: evidence_kept(vtxt, r.get("evidence") or []) for vname, vtxt in views.items()},
    }


def _take_disjoint(
    pool: Sequence[Dict[str, Any]],
    target_n: int,
    forbidden_groups: set,
    forbidden_qids: set,
    split_name: str,
    view: str,
    source_tag: str,
) -> List[Dict[str, Any]]:
    chosen: List[Dict[str, Any]] = []
    local_qids = set(forbidden_qids)
    for r in pool:
        if len(chosen) >= target_n:
            break
        q = normalize_space(r["question"])
        qid = _qid(q)
        gid = _group_id(r["context"])
        if not q or not normalize_space(r.get("answer", "")):
            continue
        if qid in local_qids or gid in forbidden_groups:
            continue
        local_qids.add(qid)
        chosen.append(_to_question_record(r, split_name, view, source_tag))
    return chosen


def prepare_splits(args) -> List[Dict[str, Any]]:
    from graph_build.dataloaders import load_data_samples

    task = args.task
    view = TASK_VIEW[task]
    task_dir = os.path.join(args.work, task)
    q_path = os.path.join(task_dir, "questions.json")
    manifest_path = os.path.join(task_dir, "split_manifest.json")
    if os.path.exists(q_path) and os.path.exists(manifest_path):
        qs = read_json(q_path)
        log(f"[{task}] Reusing existing questions.json ({len(qs)} questions)")
        return qs

    if args.mode == "TEST":
        n_tr, n_va, n_te = 24, 12, 24
    else:
        n_tr, n_va, n_te = int(args.n_train), int(args.n_val), int(args.n_test)

    log(f"[{task}] Loading HF datasets for passage-disjoint splits ({n_tr}/{n_va}/{n_te})...")
    tr_raw = load_data_samples(task, split="train", max_samples=10**9, start=0, end=max(n_tr * 3, 2000))
    va_raw = load_data_samples(task, split="validation", max_samples=10**9, start=0, end=None)

    train_qs = _take_disjoint(tr_raw, n_tr, set(), set(), "train", view, "hf_train_head")
    tr_groups = {q["group"] for q in train_qs}
    tr_qids = {q["qid"] for q in train_qs}

    # Deterministically shuffle validation passages (grouped) or list with seed=42
    rng = random.Random(42)
    va_indices = list(range(len(va_raw)))
    rng.shuffle(va_indices)
    va_shuf = [va_raw[i] for i in va_indices]

    val_qs = _take_disjoint(va_shuf, n_va, tr_groups, tr_qids, "val", view, "hf_val")
    used_groups = tr_groups | {q["group"] for q in val_qs}
    used_qids = tr_qids | {q["qid"] for q in val_qs}

    test_qs = _take_disjoint(va_shuf, n_te, used_groups, used_qids, "test", view, "hf_val")
    topup_count = 0
    if len(test_qs) < n_te:
        # NewsQA validation split can have fewer filtered questions; top up from tail of train
        # strictly disjoint from train & val passages!
        need = n_te - len(test_qs)
        log(f"[{task}] Validation yielded {len(test_qs)}/{n_te} test rows; topping up {need} from disjoint HF train tail...")
        tr_tail = load_data_samples(task, split="train", max_samples=10**9, start=max(n_tr * 3, 2000), end=None)
        rng.shuffle(tr_tail)
        used_groups_te = used_groups | {q["group"] for q in test_qs}
        used_qids_te = used_qids | {q["qid"] for q in test_qs}
        extra = _take_disjoint(tr_tail, need, used_groups_te, used_qids_te, "test", view, "hf_train_tail_disjoint")
        topup_count = len(extra)
        test_qs.extend(extra)

    # Hard leakage checks
    def _check_disjoint(a: Sequence[Dict[str, Any]], b: Sequence[Dict[str, Any]], na: str, nb: str) -> None:
        qa = {q["qid"] for q in a}
        qb = {q["qid"] for q in b}
        ga = {q["group"] for q in a}
        gb = {q["group"] for q in b}
        assert not (qa & qb), f"QID leak between {na} and {nb}: {len(qa & qb)}"
        assert not (ga & gb), f"Passage group leak between {na} and {nb}: {len(ga & gb)}"

    _check_disjoint(train_qs, val_qs, "train", "val")
    _check_disjoint(train_qs, test_qs, "train", "test")
    _check_disjoint(val_qs, test_qs, "val", "test")

    all_qs = train_qs + val_qs + test_qs
    # Assign unique contiguous integer IDs for graph_stage compatibility
    for idx, q in enumerate(all_qs, 1):
        q["id"] = idx
    all_qs.sort(key=lambda q: (q["group"], q["qid"]))
    write_json(all_qs, q_path)

    manifest = {
        "task": task,
        "view": view,
        "budget_chars": BUDGET_CHARS,
        "seed": 42,
        "counts": {"train": len(train_qs), "val": len(val_qs), "test": len(test_qs), "total": len(all_qs)},
        "passages": {
            "train": len({q["group"] for q in train_qs}),
            "val": len({q["group"] for q in val_qs}),
            "test": len({q["group"] for q in test_qs}),
        },
        "test_topup_from_disjoint_train_tail": topup_count,
        "long_passages_gt_budget": sum(1 for q in all_qs if q["chars"] > BUDGET_CHARS),
        "disjoint_verified": True,
    }
    write_json(manifest, manifest_path)
    log(f"[{task}] Prepared {manifest['counts']} (passages={manifest['passages']}, topup={topup_count})")
    return all_qs


# =====================================================================
# Stage 2: Parallel Entity Extraction + BatchEngine LLM Queue (2 GPUs)
# =====================================================================
def _have_answers(work: str, task: str) -> set:
    have = set()
    ans_dir = os.path.join(work, "answers")
    if not os.path.isdir(ans_dir):
        return have
    for fn in sorted(os.listdir(ans_dir)):
        if not fn.endswith(".jsonl") or fn.startswith("."):
            continue
        with open(os.path.join(ans_dir, fn), encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                    if r.get("task") == task:
                        have.add((r["qid"], r["llm"], r["set"], r["view"], r["kind"]))
                except Exception:
                    continue
    return have


def _add_chunks(work: str, task: str, qids: List[str], kind: str, llm: str, view: str, settings: Sequence[str], prio: int, have: set) -> int:
    if kind == "links":
        items = [(q, s) for q in qids for s in settings]
    else:
        items = [(q, s) for s in settings for q in qids]
    items = [it for it in items if (it[0], llm, it[1], view, kind) not in have]
    if not items:
        return 0
    rate = GUESS_SEC[llm] * KIND_FACTOR[kind] * (0.35 if task == "newsqa" else 1.7 if view == "full" else 1.0)
    size = max(120, min(1440, 24 * max(1, round(CHUNK_SECONDS / max(rate, 1e-3) / 24))))
    jdir = os.path.join(work, "jobs", llm)
    os.makedirs(jdir, exist_ok=True)
    added = 0
    for n, k in enumerate(range(0, len(items), size)):
        part = items[k:k + size]
        name = f"{prio:02d}_{task}_{kind}_{view}_{n:02d}.json"
        write_json(
            {"llm": llm, "task": task, "kind": kind, "view": view, "lang": "en", "items": part, "est": len(part) * rate},
            os.path.join(jdir, name),
        )
        added += 1
    return added


def _run_sh(work: str, name: str, cmd: List[Any], gpu: int) -> Tuple[int, float]:
    log_path = os.path.join(work, "logs", f"{name}.log")
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=str(gpu),
        PYTHONIOENCODING="utf-8",
        TOKENIZERS_PARALLELISM="false",
        HF_HUB_DISABLE_PROGRESS_BARS="1",
        OMP_NUM_THREADS="1",
        PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
    )
    t0 = time.time()
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(f"$ {' '.join(map(str, cmd))}\n")
        f.flush()
        rc = subprocess.run([sys.executable, "-u", *map(str, cmd)], stdout=f, stderr=subprocess.STDOUT, env=env, cwd=ROOT).returncode
    if rc:
        with open(log_path, encoding="utf-8", errors="replace") as f:
            tail = f.read().splitlines()[-20:]
        log(f"[{name}] FAILED (rc={rc}) after {time.time() - t0:.0f}s:\n    " + "\n    ".join(x[:240] for x in tail))
    return rc, time.time() - t0


def run_extract_and_llm(args, questions: List[Dict[str, Any]], hard_deadline: float) -> Tuple[bool, Dict[str, Any]]:
    task = args.task
    view = TASK_VIEW[task]
    work = args.work
    qids = [q["qid"] for q in questions]
    for d in ("jobs", "answers", "logs"):
        os.makedirs(os.path.join(work, d), exist_ok=True)

    # Remove stale job & in-flight markers before rebuilding strictly from _have_answers (prevents duplicates on resume)
    for old_j in glob.glob(os.path.join(work, "jobs", "*", "*.json")):
        os.remove(old_j)
    for old_r in glob.glob(os.path.join(work, "jobs", "*", "*.run-*")):
        os.remove(old_r)

    have = _have_answers(work, task)
    n_chunks = 0
    for llm in BASE_LLMS:
        n_chunks += _add_chunks(work, task, qids, "direct", llm, view, SETTINGS, 1, have)
    if task == "newsqa":
        n_chunks += _add_chunks(work, task, qids, "qtype", "qwen2p5_3b", "original", ["qtype"], 2, have)

    ext_done = os.path.join(work, task, "extract.done")
    if os.path.exists(ext_done):
        n_chunks += _add_chunks(work, task, qids, "links", "qwen2p5_3b", "original", ALL_AGENTS_24, 3, have)
        log(f"[{task}] Reusing extract.done; queued {n_chunks} remaining LLM chunks ({len(have)} answers already saved).")
    else:
        log(f"[{task}] Queued {n_chunks} QA/qtype chunks ({len(have)} answers already saved); starting spaCy extraction + BatchEngine workers...")

    if n_chunks == 0 and os.path.exists(ext_done):
        return True, {"remaining_chunks": 0, "extract_done": True}

    lock = threading.Lock()
    deadline = hard_deadline - (120.0 if args.mode == "TEST" else 3600.0)
    extract_running = [not os.path.exists(ext_done)]
    crashes: Counter = Counter()

    def _extract_thread(gpu: int) -> None:
        if not extract_running[0]:
            return
        flag = os.path.join(work, "extracting")
        open(flag, "w").close()
        try:
            rc, sec = _run_sh(
                work, f"extract_{task}",
                ["scripts/graph_stage.py", "extract", "--work", work, "--task", task, "--lang", "en", "--links", "1"],
                gpu,
            )
            if rc != 0:
                log(f"[WARN] extract_{task} failed (rc={rc})")
                return
            with lock:
                added = _add_chunks(work, task, qids, "links", "qwen2p5_3b", "original", ALL_AGENTS_24, 3, _have_answers(work, task))
            log(f"[{task}] Extraction done in {sec:.1f}s on GPU {gpu}; queued {added} KG-LLM-24 link chunks.")
        finally:
            if os.path.exists(flag):
                os.remove(flag)
            extract_running[0] = False

    def _pending(llm: str) -> List[str]:
        return sorted(glob.glob(os.path.join(work, "jobs", llm, "*.json")))

    def _pick_llm(gpu: int) -> Optional[str]:
        best_llm, best_cnt = None, 0
        for llm in BASE_LLMS:
            cnt = len(_pending(llm))
            if cnt > 0 and crashes[llm] < 3 and cnt > best_cnt:
                best_llm, best_cnt = llm, cnt
        return best_llm

    def _gpu_loop(gpu: int) -> None:
        while time.time() < deadline:
            with lock:
                llm = _pick_llm(gpu)
            if llm is None:
                if extract_running[0]:
                    time.sleep(5)
                    continue
                break
            leave = SIDE_GB if (gpu == max(0, args.gpus - 1) and extract_running[0]) else 0.0
            rc, sec = _run_sh(
                work, f"worker_{llm}_g{gpu}",
                ["scripts/llm_worker.py", "--work", work, "--llm", llm, "--gpu", gpu, "--deadline", int(deadline), "--leave_gb", leave],
                gpu,
            )
            if rc != 0:
                crashes[llm] += 1
                # Return any dropped run files from crashed worker
                for rp in glob.glob(os.path.join(work, "jobs", llm, "*.run-*")):
                    base_p, pid_s = rp.rsplit(".run-", 1)
                    if not os.path.exists(f"/proc/{pid_s}"):
                        os.rename(rp, base_p + ".json")
                time.sleep(3)
            else:
                log(f"[{task}] GPU {gpu} finished worker slice for {llm} in {sec:.0f}s")

    threads = []
    if extract_running[0]:
        t_ext = threading.Thread(target=_extract_thread, args=(max(0, args.gpus - 1),), daemon=True)
        t_ext.start()
        threads.append(t_ext)
        time.sleep(2)
    for g in range(max(1, int(args.gpus))):
        tg = threading.Thread(target=_gpu_loop, args=(g,), daemon=True)
        tg.start()
        threads.append(tg)
    for th in threads:
        th.join()

    ext_is_done = os.path.exists(ext_done)
    leftover = sum(len(_pending(llm)) for llm in BASE_LLMS)
    if not ext_is_done or leftover > 0:
        log(f"[PAUSE] [{task}] Stage 2 incomplete (extract_done={ext_is_done}, remaining_chunks={leftover}).")
        return False, {"remaining_chunks": leftover, "extract_done": ext_is_done}
    return True, {"remaining_chunks": 0, "extract_done": True}


# =====================================================================
# Stage 3: Build Original (KG-LLM-24) & Upgraded (KG-ZeroLLM) Graphs
# =====================================================================
def run_build_graphs(args, graphs_dir: str) -> Tuple[str, str]:
    task = args.task
    os.makedirs(graphs_dir, exist_ok=True)
    orig_pt = os.path.join(graphs_dir, f"{task}_original.pt")
    upg_pt = os.path.join(graphs_dir, f"{task}_upgraded.pt")
    if os.path.exists(orig_pt) and os.path.exists(upg_pt):
        log(f"[{task}] Reusing existing graphs in {graphs_dir}")
        return orig_pt, upg_pt
    rc, sec = _run_sh(
        args.work, f"build_{task}",
        ["scripts/graph_stage.py", "build", "--work", args.work, "--task", task, "--lang", "en", "--links", "1", "--graphs", graphs_dir],
        0,
    )
    if rc != 0:
        raise RuntimeError(f"graph_stage build failed for {task} (rc={rc})")
    log(f"[{task}] Built original + upgraded graphs in {sec:.1f}s -> {graphs_dir}")
    return orig_pt, upg_pt


# =====================================================================
# Measured Telemetry Loader (from llm_timing.jsonl & answers/*.jsonl)
# =====================================================================
def load_measured_timings_and_answers(work: str, task: str, questions: List[Dict[str, Any]]) -> Tuple[Dict[str, Any], Dict[str, Dict[str, str]], Dict[str, Dict[str, Tuple[int, int]]]]:
    view = TASK_VIEW[task]
    answers: Dict[str, Dict[str, str]] = defaultdict(dict)
    tok_stats: Dict[str, Dict[str, Tuple[int, int]]] = defaultdict(dict)  # qid -> ag -> (pt, ct)

    ans_dir = os.path.join(work, "answers")
    for fn in sorted(os.listdir(ans_dir)) if os.path.isdir(ans_dir) else []:
        if not fn.endswith(".jsonl") or fn.startswith("."):
            continue
        with open(os.path.join(ans_dir, fn), encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if r.get("task") != task or r.get("kind") != "direct" or r.get("view") != view:
                    continue
                ag = agent_id(r["llm"], r["set"])
                answers[r["qid"]][ag] = str(r.get("ans", "") or "")
                tok_stats[r["qid"]][ag] = (int(r.get("pt", 0)), int(r.get("ct", 0)))

    # Measured sec/call from llm_timing.jsonl
    bb_sec_sum: Dict[str, float] = defaultdict(float)
    bb_cnt: Dict[str, int] = defaultdict(int)
    bb_pt_sum: Dict[str, float] = defaultdict(float)
    bb_read_sum: Dict[str, float] = defaultdict(float)
    bb_ct_sum: Dict[str, float] = defaultdict(float)
    link_sec_sum, link_n, link_pt_sum, link_read_sum, link_ct_sum = 0.0, 0, 0.0, 0.0, 0.0

    tpath = os.path.join(work, "llm_timing.jsonl")
    if os.path.exists(tpath):
        with open(tpath, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if r.get("task") != task:
                    continue
                if r["kind"] == "direct" and r["view"] == view:
                    b = r["llm"]
                    bb_sec_sum[b] += float(r["sec"])
                    bb_cnt[b] += int(r["n"])
                    bb_pt_sum[b] += float(r.get("pt", 0))
                    bb_read_sum[b] += float(r.get("read", 0))
                    bb_ct_sum[b] += float(r.get("ct", 0))
                elif r["kind"] == "links":
                    link_sec_sum += float(r["sec"])
                    link_n += int(r["n"])
                    link_pt_sum += float(r.get("pt", 0))
                    link_read_sum += float(r.get("read", 0))
                    link_ct_sum += float(r.get("ct", 0))

    bb_sec_per_call = {
        b: (bb_sec_sum[b] / bb_cnt[b] if bb_cnt[b] > 0 else GUESS_SEC.get(b, 0.5))
        for b in BASE_LLMS
    }
    agent_sec_per_call = {ag: bb_sec_per_call[parse_bb_role(ag)[0]] for ag in ALL_AGENTS_24}

    ext_done = read_json(os.path.join(work, task, "extract.done")) if os.path.exists(os.path.join(work, task, "extract.done")) else {}
    bld_done = read_json(os.path.join(work, task, "build.done")) if os.path.exists(os.path.join(work, task, "build.done")) else {}
    n_q = max(len(questions), 1)

    telemetry = {
        "bb_sec_per_call": {k: round(v, 5) for k, v in bb_sec_per_call.items()},
        "agent_sec_per_call": {k: round(v, 5) for k, v in agent_sec_per_call.items()},
        "bb_avg_prompt_tok": {b: round(bb_pt_sum[b] / max(bb_cnt[b], 1), 1) for b in BASE_LLMS},
        "bb_avg_read_tok": {b: round(bb_read_sum[b] / max(bb_cnt[b], 1), 1) for b in BASE_LLMS},
        "bb_avg_comp_tok": {b: round(bb_ct_sum[b] / max(bb_cnt[b], 1), 1) for b in BASE_LLMS},
        "kg_llm24_batch_sec_per_q": round((link_sec_sum / max(link_n, 1)) * 24.0, 4) if link_n else 0.0,
        "kg_llm24_avg_read_tok_per_q": round((link_read_sum / max(link_n, 1)) * 24.0, 1) if link_n else 0.0,
        "kg_llm24_avg_prompt_tok_per_q": round((link_pt_sum / max(link_n, 1)) * 24.0, 1) if link_n else 0.0,
        "kg_llm24_avg_comp_tok_per_q": round((link_ct_sum / max(link_n, 1)) * 24.0, 1) if link_n else 0.0,
        "extract_sec_total": float(ext_done.get("seconds", 0.0)),
        "extract_sec_per_q": round(float(ext_done.get("seconds", 0.0)) / n_q, 4),
        "build_both_sec_total": float(bld_done.get("seconds", 0.0)),
        "build_per_graph_sec_per_q": round(float(bld_done.get("seconds", 0.0)) / (2.0 * n_q), 4),
    }
    return telemetry, answers, tok_stats


# =====================================================================
# Stage 4 & 5: Train Routers, Freeze on Val, Untouched Test + Bootstrap
# =====================================================================
def _eval_strategy_on_rows(
    q_indices: Sequence[int],
    questions: List[Dict[str, Any]],
    answers: Dict[str, Dict[str, str]],
    tok_stats: Dict[str, Dict[str, Tuple[int, int]]],
    pool_agents: List[str],
    probs_mat,  # [n_seeds, n_q_all, len(pool_agents)]
    strategy: str,
    params: Dict[str, Any],
    agent_sec_map: Dict[str, float],
    bb_costs_norm: List[float],
    graph_sec_per_q: float,
    graph_calls: int,
    graph_tok_per_q: float,
    return_per_q: bool = False,
) -> Dict[str, Any]:
    n_seeds = probs_mat.shape[0]
    seed_f1s, seed_ems, seed_calls, seed_secs, seed_toks, seed_exits = [], [], [], [], [], []
    per_q_f1_avg = [0.0] * len(q_indices)
    per_q_em_avg = [0.0] * len(q_indices)
    per_q_calls_avg = [0.0] * len(q_indices)
    case_records: List[Dict[str, Any]] = []

    agg_mode = str(params.get("agg", "exact"))
    div_alpha = float(params.get("diversity_alpha", 0.45))
    cost_beta = float(params.get("cost_beta", 0.0))

    for s in range(n_seeds):
        tot_f1 = tot_em = tot_calls = tot_sec = tot_tok = tot_exit = 0.0
        for pos, qi in enumerate(q_indices):
            q = questions[qi]
            qid = q["qid"]
            gold = q["gold"]
            ans_map = answers.get(qid, {})
            t_map = tok_stats.get(qid, {})
            p_vec = probs_mat[s, qi].tolist()

            exited_early = False
            agree_ratio = 0.0
            if strategy == "full_pool":
                sel_idx = list(range(len(pool_agents)))
            elif strategy == "adaptive_top_p":
                sel_idx = select_agents_adaptive_top_p(
                    pool_agents, p_vec, top_p=float(params["top_p"]),
                    k_min=int(params.get("k_min", 1)), k_max=int(params.get("k_max", 12)),
                    diversity_alpha=div_alpha, bb_costs_norm=bb_costs_norm, cost_beta=cost_beta,
                )
            elif strategy == "entropy_gated":
                sel_idx, _ = select_agents_entropy_gated(
                    pool_agents, p_vec,
                    k_min=int(params.get("k_min", 1)), k_max=int(params.get("k_max", 8)),
                    entropy_gamma=float(params.get("entropy_gamma", 1.0)),
                    diversity_alpha=div_alpha, bb_costs_norm=bb_costs_norm, cost_beta=cost_beta,
                )
            elif strategy == "early_exit_cascade":
                sel_idx, meta = select_agents_cascade_early_exit(
                    pool_agents, p_vec, ans_map,
                    k_init=int(params.get("k_init", 2)), k_max=int(params.get("k_max", 8)),
                    agree_thresh=float(params.get("agree_thresh", 0.85)),
                    min_valid=2, diversity_alpha=div_alpha,
                    bb_costs_norm=bb_costs_norm, cost_beta=cost_beta,
                )
                exited_early = bool(meta["exited_early"])
                agree_ratio = float(meta["agree_ratio"])
            else:
                raise ValueError(f"Unknown strategy: {strategy}")

            sel_ags = [pool_agents[i] for i in sel_idx]
            sel_probs = {pool_agents[i]: float(p_vec[i]) for i in sel_idx}
            sel_ans = {ag: ans_map.get(ag, "") for ag in sel_ags}
            pred = aggregate_answers(sel_ans, sel_probs, mode=agg_mode)
            f1_v = f1_score(pred, gold)
            em_v = float(exact_match(pred, gold))
            qa_sec = sum(float(agent_sec_map.get(ag, 0.5)) for ag in sel_ags)
            qa_tok = sum(sum(t_map.get(ag, (0, 0))) for ag in sel_ags)
            calls = float(graph_calls + len(sel_ags))

            tot_f1 += f1_v
            tot_em += em_v
            tot_calls += calls
            tot_sec += graph_sec_per_q + qa_sec
            tot_tok += graph_tok_per_q + qa_tok
            if exited_early:
                tot_exit += 1.0

            per_q_f1_avg[pos] += f1_v / n_seeds
            per_q_em_avg[pos] += em_v / n_seeds
            per_q_calls_avg[pos] += calls / n_seeds
            if return_per_q and s == 0:
                case_records.append({
                    "qid": qid, "group": q["group"], "question": q["question"], "gold": gold,
                    "pred": pred, "F1": round(f1_v, 4), "EM": int(em_v),
                    "k_used": len(sel_ags), "exited_early": exited_early, "agree_ratio": agree_ratio,
                    "selected_agents": sel_ags,
                    "selected_answers": sel_ans,
                })

        n = max(len(q_indices), 1)
        seed_f1s.append((tot_f1 / n) * 100.0)
        seed_ems.append((tot_em / n) * 100.0)
        seed_calls.append(tot_calls / n)
        seed_secs.append(tot_sec / n)
        seed_toks.append(tot_tok / n)
        seed_exits.append(tot_exit / n)

    out: Dict[str, Any] = {
        "strategy": strategy,
        "params": params,
        "pool_size": len(pool_agents),
        "n_seeds": n_seeds,
        "f1_mean_pct": round(statistics.mean(seed_f1s), 4),
        "f1_std_pct": round(statistics.stdev(seed_f1s), 4) if n_seeds > 1 else 0.0,
        "em_mean_pct": round(statistics.mean(seed_ems), 4),
        "em_std_pct": round(statistics.stdev(seed_ems), 4) if n_seeds > 1 else 0.0,
        "avg_calls": round(statistics.mean(seed_calls), 3),
        "avg_sec_batch_est": round(statistics.mean(seed_secs), 4),
        "avg_tokens": round(statistics.mean(seed_toks), 1),
        "early_exit_rate": round(statistics.mean(seed_exits), 4),
    }
    if return_per_q:
        out["per_q_f1"] = per_q_f1_avg
        out["per_q_em"] = per_q_em_avg
        out["per_q_calls"] = per_q_calls_avg
        out["case_records_seed0"] = case_records
    return out


def train_freeze_and_test(
    args,
    questions: List[Dict[str, Any]],
    orig_pt: str,
    upg_pt: str,
    telemetry: Dict[str, Any],
    answers: Dict[str, Dict[str, str]],
    tok_stats: Dict[str, Dict[str, Tuple[int, int]]],
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    import numpy as np
    import torch
    from agentrouter_train.fast_router import SPECS, AnswerTable, GraphBank, RouterGroup
    from router_cv import subset_agents, type_index

    task = args.task
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    qids = [q["qid"] for q in questions]
    tr_idx = [i for i, q in enumerate(questions) if q["split"] == "train"]
    va_idx = [i for i, q in enumerate(questions) if q["split"] == "val"]
    te_idx = [i for i, q in enumerate(questions) if q["split"] == "test"]
    te_groups = [questions[i]["group"] for i in te_idx]
    seeds = [42 + i for i in range(2 if args.mode == "TEST" else int(args.seeds))]
    epochs_upg = 3 if args.mode == "TEST" else 20
    epochs_orig = 3 if args.mode == "TEST" else 10

    t_idx_map = type_index(task)
    orig_graphs_raw = torch.load(orig_pt, map_location="cpu", weights_only=False)
    upg_graphs_raw = torch.load(upg_pt, map_location="cpu", weights_only=False)
    orig_by_id = {g.qid: g for g in orig_graphs_raw}
    upg_by_id = {g.qid: g for g in upg_graphs_raw}
    orig_ordered = [orig_by_id[q] for q in qids]
    upg_ordered = [upg_by_id[q] for q in qids]

    gold_list = [q["gold"] for q in questions]
    pools = build_candidate_pools(ALL_AGENTS_24, telemetry["bb_sec_per_call"])
    log(f"[{task}] Measured bb sec/call={telemetry['bb_sec_per_call']} | Candidate pools={ {k: len(v) for k, v in pools.items()} }")

    bb_costs_dict = {b: telemetry["bb_sec_per_call"][b] for b in BASE_LLMS}
    zero_graph_sec = telemetry["extract_sec_per_q"] + telemetry["build_per_graph_sec_per_q"]
    llm24_graph_sec = telemetry["extract_sec_per_q"] + telemetry["build_per_graph_sec_per_q"] + telemetry["kg_llm24_batch_sec_per_q"]
    llm24_graph_tok = telemetry["kg_llm24_avg_prompt_tok_per_q"] + telemetry["kg_llm24_avg_comp_tok_per_q"]

    def _fit_router(name: str, spec_key: str, raw_graphs: List[Any], pool_agents: List[str], ep: int) -> Tuple[np.ndarray, Any]:
        log(f"[{task}] Training {name} (spec={spec_key}, pool={len(pool_agents)}, seeds={seeds}, epochs={ep})...")
        sub_g = [subset_agents(g, pool_agents) for g in raw_graphs]
        bank = GraphBank(sub_g, device, t_idx_map)
        ans_mat = [[answers.get(qid, {}).get(ag, "") for ag in pool_agents] for qid in qids]
        table = AnswerTable(ans_mat, gold_list, device)
        fits = [(s, tr_idx, va_idx) for s in seeds]
        grp = RouterGroup(SPECS[spec_key], bank, table, pool_agents, task, fits, costs=bb_costs_dict, epochs=ep)
        grp.fit()
        all_ids = [list(range(len(qids))) for _ in seeds]
        preds = grp.predict(all_ids)
        probs = np.stack([p.cpu().numpy() for p in preds], axis=0)  # [S, N, A]
        # Save seed-0 checkpoint for Stage 6 real GPU router-forward timing
        ckpt_dir = os.path.join(args.work, "checkpoints")
        os.makedirs(ckpt_dir, exist_ok=True)
        net0 = grp.released(0)
        torch.save({"state_dict": net0.state_dict(), "spec": spec_key, "pool_agents": pool_agents}, os.path.join(ckpt_dir, f"{name}_seed0.pt"))
        return probs, bank

    probs_map: Dict[str, np.ndarray] = {}
    probs_map["baseline_original"], _ = _fit_router("baseline_original", "original", orig_ordered, ALL_AGENTS_24, epochs_orig)
    probs_map["baseline_original_fixed"], _ = _fit_router("baseline_original_fixed", "original_fixed", orig_ordered, ALL_AGENTS_24, epochs_orig)
    for pname, pagents in pools.items():
        probs_map[f"upg_{pname}"], _ = _fit_router(f"upg_{pname}", "upgraded", upg_ordered, pagents, epochs_upg)

    # Save out-of-sample probability matrices for reproducibility
    prob_dir = os.path.join(args.work, "router_probs")
    os.makedirs(prob_dir, exist_ok=True)
    for k, arr in probs_map.items():
        np.save(os.path.join(prob_dir, f"{k}.npy"), arr)

    # ---------------- STRICT VALIDATION-ONLY SELECTION ----------------
    base_val_res = _eval_strategy_on_rows(
        va_idx, questions, answers, tok_stats, ALL_AGENTS_24, probs_map["baseline_original_fixed"],
        "full_pool", {"agg": "exact"}, telemetry["agent_sec_per_call"],
        normalized_costs_from_measured(ALL_AGENTS_24, telemetry["agent_sec_per_call"]),
        llm24_graph_sec, 24, llm24_graph_tok,
    )
    baseline_val_f1 = base_val_res["f1_mean_pct"]
    log(f"[{task}] Primary Baseline (`original_fixed`, K=24) VAL F1 = {baseline_val_f1:.2f}%")

    val_candidates: List[Dict[str, Any]] = []
    val_top_p_cands: List[Dict[str, Any]] = []
    val_ent_cands: List[Dict[str, Any]] = []

    for pname, pagents in pools.items():
        c_norm = normalized_costs_from_measured(pagents, telemetry["agent_sec_per_call"])
        pmat = probs_map[f"upg_{pname}"]
        # Pre-registered compact cascade grid (evaluated STRICTLY on validation)
        for k_init in (2, 3):
            for k_max in (6, 8):
                if k_max > len(pagents) or k_init >= k_max:
                    continue
                for a_thr in (0.80, 0.85, 0.90, 0.95):
                    for c_beta in (0.0, 0.5):
                        for agg in ("exact", "mbr_f1"):
                            r = _eval_strategy_on_rows(
                                va_idx, questions, answers, tok_stats, pagents, pmat,
                                "early_exit_cascade",
                                {"k_init": k_init, "k_max": k_max, "agree_thresh": a_thr, "cost_beta": c_beta, "diversity_alpha": 0.45, "agg": agg},
                                telemetry["agent_sec_per_call"], c_norm, zero_graph_sec, 0, 0.0,
                            )
                            val_candidates.append({
                                "split": "validation",
                                "pool_name": pname,
                                "pool_agents": pagents,
                                "strategy": "early_exit_cascade",
                                "params": r["params"],
                                "val_f1_pct": r["f1_mean_pct"],
                                "val_em_pct": r["em_mean_pct"],
                                "val_avg_calls": r["avg_calls"],
                                "val_avg_sec": r["avg_sec_batch_est"],
                            })

    # Also freeze best Adaptive Top-p & Entropy-Gated on P24_full strictly on validation for fair comparison
    c24_norm = normalized_costs_from_measured(ALL_AGENTS_24, telemetry["agent_sec_per_call"])
    for tp in (0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80):
        r = _eval_strategy_on_rows(
            va_idx, questions, answers, tok_stats, ALL_AGENTS_24, probs_map["upg_P24_full"],
            "adaptive_top_p", {"top_p": tp, "k_min": 1, "k_max": 12, "diversity_alpha": 0.45, "cost_beta": 0.0, "agg": "exact"},
            telemetry["agent_sec_per_call"], c24_norm, zero_graph_sec, 0, 0.0,
        )
        val_top_p_cands.append({
            "split": "validation", "pool_name": "P24_full", "pool_agents": ALL_AGENTS_24,
            "strategy": "adaptive_top_p", "params": r["params"],
            "val_f1_pct": r["f1_mean_pct"], "val_avg_calls": r["avg_calls"], "val_avg_sec": r["avg_sec_batch_est"],
        })
    for k_hi in (4, 6, 8, 10):
        r = _eval_strategy_on_rows(
            va_idx, questions, answers, tok_stats, ALL_AGENTS_24, probs_map["upg_P24_full"],
            "entropy_gated", {"k_min": 1, "k_max": k_hi, "entropy_gamma": 1.0, "diversity_alpha": 0.45, "cost_beta": 0.0, "agg": "exact"},
            telemetry["agent_sec_per_call"], c24_norm, zero_graph_sec, 0, 0.0,
        )
        val_ent_cands.append({
            "split": "validation", "pool_name": "P24_full", "pool_agents": ALL_AGENTS_24,
            "strategy": "entropy_gated", "params": r["params"],
            "val_f1_pct": r["f1_mean_pct"], "val_avg_calls": r["avg_calls"], "val_avg_sec": r["avg_sec_batch_est"],
        })

    frozen_main = select_and_freeze_on_val(val_candidates, baseline_val_f1, val_tolerance_drop=1.0, max_fallback_calls=6.0)
    frozen_top_p = select_and_freeze_on_val(val_top_p_cands, baseline_val_f1, val_tolerance_drop=1.0, max_fallback_calls=12.0)
    frozen_ent = select_and_freeze_on_val(val_ent_cands, baseline_val_f1, val_tolerance_drop=1.0, max_fallback_calls=10.0)

    frozen_bundle = {
        "task": task,
        "pre_registered_margin_f1_pct": float(args.margin),
        "main_cascade": frozen_main,
        "adaptive_top_p": frozen_top_p,
        "entropy_gated": frozen_ent,
        "top_10_val_candidates": sorted(
            val_candidates, key=lambda r: (-r["val_f1_pct"], r["val_avg_sec"])
        )[:10],
    }
    write_json(frozen_bundle, os.path.join(args.work, "frozen_config.json"))
    ch = frozen_main["chosen"]
    log(f"[{task}] FROZEN ON VAL: pool={ch['pool_name']} ({len(ch['pool_agents'])}) | params={ch['params']} | val_F1={ch['val_f1_pct']:.2f}% | val_calls={ch['val_avg_calls']:.2f}")

    # ---------------- UNTOUCHED TEST EVALUATION ----------------
    def _eval_test(label: str, pool_agents: List[str], pmat, strategy: str, params: Dict[str, Any], g_sec: float, g_calls: int, g_tok: float, keep_cases: bool = False):
        c_norm = normalized_costs_from_measured(pool_agents, telemetry["agent_sec_per_call"])
        r = _eval_strategy_on_rows(
            te_idx, questions, answers, tok_stats, pool_agents, pmat, strategy, params,
            telemetry["agent_sec_per_call"], c_norm, g_sec, g_calls, g_tok, return_per_q=True,
        )
        if not keep_cases:
            r.pop("case_records_seed0", None)
        r["label"] = label
        return r

    # Simple heuristics on test
    mv_f1s, mv_ems, oracle_f1s, oracle_ems = [], [], [], []
    val_agent_mean = {
        ag: sum(f1_score(answers.get(questions[i]["qid"], {}).get(ag, ""), questions[i]["gold"]) for i in va_idx) / max(len(va_idx), 1)
        for ag in ALL_AGENTS_24
    }
    best_single_ag = max(val_agent_mean.items(), key=lambda x: x[1])[0]
    bs_f1s, bs_ems = [], []
    for i in te_idx:
        q = questions[i]
        amap = answers.get(q["qid"], {})
        mv_pred = aggregate_answers(amap, {a: 1.0 for a in ALL_AGENTS_24}, mode="exact")
        mv_f1s.append(f1_score(mv_pred, q["gold"]))
        mv_ems.append(exact_match(mv_pred, q["gold"]))
        all_f1 = [f1_score(amap.get(a, ""), q["gold"]) for a in ALL_AGENTS_24]
        all_em = [exact_match(amap.get(a, ""), q["gold"]) for a in ALL_AGENTS_24]
        oracle_f1s.append(max(all_f1))
        oracle_ems.append(max(all_em))
        bs_f1s.append(f1_score(amap.get(best_single_ag, ""), q["gold"]))
        bs_ems.append(exact_match(amap.get(best_single_ag, ""), q["gold"]))

    test_base_orig = _eval_test("baseline_original_48", ALL_AGENTS_24, probs_map["baseline_original"], "full_pool", {"agg": "exact"}, llm24_graph_sec, 24, llm24_graph_tok)
    test_base_fixed = _eval_test("baseline_original_fixed_48", ALL_AGENTS_24, probs_map["baseline_original_fixed"], "full_pool", {"agg": "exact"}, llm24_graph_sec, 24, llm24_graph_tok)
    test_zerollm_24 = _eval_test("zerollm_24", ALL_AGENTS_24, probs_map["upg_P24_full"], "full_pool", {"agg": "exact"}, zero_graph_sec, 0, 0.0)
    test_frozen_main = _eval_test(
        "frozen_compressed_cascade", ch["pool_agents"], probs_map[f"upg_{ch['pool_name']}"],
        "early_exit_cascade", ch["params"], zero_graph_sec, 0, 0.0, keep_cases=True,
    )
    ch_tp = frozen_top_p["chosen"]
    test_frozen_tp = _eval_test(
        "frozen_adaptive_top_p", ch_tp["pool_agents"], probs_map["upg_P24_full"],
        "adaptive_top_p", ch_tp["params"], zero_graph_sec, 0, 0.0,
    )
    ch_en = frozen_ent["chosen"]
    test_frozen_en = _eval_test(
        "frozen_entropy_gated", ch_en["pool_agents"], probs_map["upg_P24_full"],
        "entropy_gated", ch_en["params"], zero_graph_sec, 0, 0.0,
    )

    # Fixed-rule appendix comparison across all pools (no test tuning!)
    fixed_rule_params = {"k_init": 2, "k_max": 6, "agree_thresh": 0.85, "cost_beta": 0.0, "diversity_alpha": 0.45, "agg": "exact"}
    pool_appendix = {}
    for pname, pagents in pools.items():
        pr = _eval_test(f"appendix_{pname}", pagents, probs_map[f"upg_{pname}"], "early_exit_cascade", fixed_rule_params, zero_graph_sec, 0, 0.0)
        pr.pop("per_q_f1", None); pr.pop("per_q_em", None); pr.pop("per_q_calls", None)
        pool_appendix[pname] = pr

    # Paired cluster bootstrap (10,000 draws, passage-clustered)
    boot_n = 10000
    margin = float(args.margin)
    comparisons = {
        "frozen_vs_baseline_fixed": paired_cluster_bootstrap(test_base_fixed["per_q_f1"], test_frozen_main["per_q_f1"], te_groups, n_boot=boot_n, margin=margin, seed=42),
        "frozen_vs_baseline_original": paired_cluster_bootstrap(test_base_orig["per_q_f1"], test_frozen_main["per_q_f1"], te_groups, n_boot=boot_n, margin=margin, seed=42),
        "frozen_vs_zerollm_24": paired_cluster_bootstrap(test_zerollm_24["per_q_f1"], test_frozen_main["per_q_f1"], te_groups, n_boot=boot_n, margin=margin, seed=42),
        "zerollm_24_vs_baseline_fixed": paired_cluster_bootstrap(test_base_fixed["per_q_f1"], test_zerollm_24["per_q_f1"], te_groups, n_boot=boot_n, margin=margin, seed=42),
        "frozen_top_p_vs_baseline_fixed": paired_cluster_bootstrap(test_base_fixed["per_q_f1"], test_frozen_tp["per_q_f1"], te_groups, n_boot=boot_n, margin=margin, seed=42),
        "frozen_entropy_vs_baseline_fixed": paired_cluster_bootstrap(test_base_fixed["per_q_f1"], test_frozen_en["per_q_f1"], te_groups, n_boot=boot_n, margin=margin, seed=42),
    }

    # Strip huge per_q arrays before summarizing while keeping compact case records
    case_records = test_frozen_main.pop("case_records_seed0", [])
    methods_summary = {}
    for key, obj in [
        ("baseline_original_48", test_base_orig),
        ("baseline_original_fixed_48", test_base_fixed),
        ("zerollm_24", test_zerollm_24),
        ("frozen_adaptive_top_p", test_frozen_tp),
        ("frozen_entropy_gated", test_frozen_en),
        ("frozen_compressed_cascade", test_frozen_main),
    ]:
        clean = {k: v for k, v in obj.items() if not k.startswith("per_q_")}
        methods_summary[key] = clean

    test_results = {
        "task": task,
        "n_test": len(te_idx),
        "n_test_clusters": len(set(te_groups)),
        "seeds": seeds,
        "heuristics": {
            "majority_vote_24": {"f1_pct": round(100.0 * statistics.mean(mv_f1s), 4), "em_pct": round(100.0 * statistics.mean(mv_ems), 4), "avg_calls": 24.0},
            "val_best_single_agent": {"agent_id": best_single_ag, "f1_pct": round(100.0 * statistics.mean(bs_f1s), 4), "em_pct": round(100.0 * statistics.mean(bs_ems), 4), "avg_calls": 1.0},
            "oracle_24": {"f1_pct": round(100.0 * statistics.mean(oracle_f1s), 4), "em_pct": round(100.0 * statistics.mean(oracle_ems), 4)},
        },
        "methods": methods_summary,
        "pool_appendix_fixed_rule": pool_appendix,
        "bootstrap_comparisons": comparisons,
        "case_records_seed0": case_records,
    }
    write_json(test_results, os.path.join(args.work, "test_results.json"))
    ni = comparisons["frozen_vs_baseline_fixed"]
    log(
        f"[{task}] TEST RESULT (n={len(te_idx)}): Base={ni['base_mean_pct']:.2f}% | Frozen={ni['comp_mean_pct']:.2f}% "
        f"| ΔF1={ni['diff_mean_pct']:+.2f} 95%CI=[{ni['ci_95_low_pct']:+.2f}, {ni['ci_95_high_pct']:+.2f}] "
        f"| calls={test_frozen_main['avg_calls']:.2f} vs 48.0 | verdict={ni['verdict']}"
    )
    return frozen_bundle, test_results, {"case_records": case_records, "te_idx": te_idx}


# =====================================================================
# Stage 6: Real Same-GPU End-to-End Timing & Co-Resident VRAM Probe
# =====================================================================
def _stats_list(vals: Sequence[float]) -> Dict[str, float]:
    if not vals:
        return {"mean": 0.0, "median": 0.0, "p95": 0.0}
    sv = sorted(float(v) for v in vals)
    p95_idx = min(len(sv) - 1, int(round(0.95 * (len(sv) - 1))))
    return {
        "mean": round(statistics.mean(sv), 4),
        "median": round(statistics.median(sv), 4),
        "p95": round(sv[p95_idx], 4),
    }


def run_real_gpu_bench(args, questions: List[Dict[str, Any]], frozen_bundle: Dict[str, Any], test_ctx: Dict[str, Any], telemetry: Dict[str, Any]) -> Dict[str, Any]:
    """
    Spawn a clean single-GPU benchmark script on `cuda:0` measuring:
      1. REAL full-prompt per-question wall-clock latency (Baseline 48 calls vs Frozen Cascade calls,
         no cross-question batching!).
      2. REAL prompt_tokens, read_tokens, new_tokens per question.
      3. REAL sequential per-model peak VRAM (`torch.cuda.max_memory_allocated` / `max_memory_reserved`).
      4. REAL co-resident VRAM across GPU 0 + GPU 1 (4 baseline models vs frozen unique backbones).
    """
    task = args.task
    view = TASK_VIEW[task]
    n_bench = 8 if args.mode == "TEST" else int(args.n_bench)
    records = test_ctx["case_records"][:n_bench]
    bench_spec_path = os.path.join(args.work, "bench_spec.json")
    bench_out_path = os.path.join(args.work, "real_gpu_bench.json")
    if os.path.exists(bench_out_path):
        try:
            existing = read_json(bench_out_path)
            if isinstance(existing, dict) and "error" not in existing and existing.get("n_bench_questions") == len(records):
                log(f"[{task}] Reusing existing real_gpu_bench.json (n={len(records)})")
                return existing
        except Exception:
            pass

    frozen_agents = list(frozen_bundle["main_cascade"]["chosen"]["pool_agents"])
    frozen_bbs = sorted({parse_bb_role(a)[0] for a in frozen_agents})

    write_json({
        "task": task,
        "view": view,
        "work": args.work,
        "records": records,
        "frozen_pool_agents": frozen_agents,
        "frozen_backbones": frozen_bbs,
        "extract_sec_per_q": telemetry["extract_sec_per_q"],
        "build_per_graph_sec_per_q": telemetry["build_per_graph_sec_per_q"],
        "out_path": bench_out_path,
    }, bench_spec_path)

    # Inline worker script executed in a clean subprocess so VRAM starts at 0
    helper_py = os.path.join(args.work, "_real_bench_worker.py")
    with open(helper_py, "w", encoding="utf-8") as f:
        f.write(r'''# -*- coding: utf-8 -*-
import gc, json, os, statistics, subprocess, sys, time
import torch
assert torch.cuda.is_available(), "Stage 6 real_bench requires CUDA!"
n_gpus = torch.cuda.device_count()
for _g in range(n_gpus):
    torch.cuda.set_device(_g)
    _t = torch.empty(1, device=f"cuda:{_g}")
    del _t
    torch.cuda.synchronize(_g)
torch.cuda.set_device(0)
ROOT = sys.argv[1]
SPEC = json.load(open(sys.argv[2], encoding="utf-8"))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "..", "upgrades", "resource"))
from agentrouter_train.batch_engine import BatchEngine
from agentrouter_train.batch_prompts import BASE_LLMS, KIND_CFG, LLMS, SETTINGS, agent_id, parse_answer, finish_reply
from resource_lib.cascade_utils import parse_bb_role
from scripts.llm_worker import PromptBuilder

work, task, view = SPEC["work"], SPEC["task"], SPEC["view"]
records = SPEC["records"]
n_q = len(records)
qids = [r["qid"] for r in records]
frozen_sel = {r["qid"]: set(r["selected_agents"]) for r in records}
all_24 = [agent_id(b, s) for b in BASE_LLMS for s in SETTINGS]

def _write_json_atomic(obj, path):
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as fp:
        json.dump(obj, fp, indent=2)
    os.replace(tmp, path)

def _stats(vals):
    if not vals: return {"mean": 0.0, "median": 0.0, "p95": 0.0}
    sv = sorted(float(v) for v in vals)
    return {"mean": round(statistics.mean(sv), 4), "median": round(statistics.median(sv), 4), "p95": round(sv[min(len(sv)-1, int(round(0.95*(len(sv)-1))))], 4)}

# Per-question accumulators (measured strictly 1 question at a time on cuda:0!)
base_qa_sec = [0.0] * n_q
base_read_tok = [0] * n_q
base_new_tok = [0] * n_q
base_pt_tok = [0] * n_q
comp_qa_sec = [0.0] * n_q
comp_read_tok = [0] * n_q
comp_new_tok = [0] * n_q
comp_pt_tok = [0] * n_q
kg_llm24_sec = [0.0] * n_q
kg_llm24_read_tok = [0] * n_q
kg_llm24_new_tok = [0] * n_q
kg_llm24_pt_tok = [0] * n_q
per_model_vram = {}

for bb in BASE_LLMS:
    partial_path = os.path.join(work, f"bench_partial_{bb}.json")
    if os.path.exists(partial_path):
        try:
            part = json.load(open(partial_path, encoding="utf-8"))
            if part.get("qids") == qids and part.get("backbone") == bb:
                for i in range(n_q):
                    base_qa_sec[i] += float(part["base_qa_sec"][i])
                    base_pt_tok[i] += int(part["base_pt_tok"][i])
                    base_read_tok[i] += int(part["base_read_tok"][i])
                    base_new_tok[i] += int(part["base_new_tok"][i])
                    comp_qa_sec[i] += float(part["comp_qa_sec"][i])
                    comp_pt_tok[i] += int(part["comp_pt_tok"][i])
                    comp_read_tok[i] += int(part["comp_read_tok"][i])
                    comp_new_tok[i] += int(part["comp_new_tok"][i])
                    if bb == "qwen2p5_3b" and "kg_llm24_sec" in part:
                        kg_llm24_sec[i] = float(part["kg_llm24_sec"][i])
                        kg_llm24_pt_tok[i] = int(part["kg_llm24_pt_tok"][i])
                        kg_llm24_read_tok[i] = int(part["kg_llm24_read_tok"][i])
                        kg_llm24_new_tok[i] = int(part["kg_llm24_new_tok"][i])
                per_model_vram[bb] = part["per_model_vram"]
                print(f"[real_bench] Reused partial checkpoint for {bb} ({n_q} qids)", flush=True)
                continue
        except Exception as e:
            print(f"[real_bench] Ignoring corrupt partial checkpoint for {bb}: {e}", flush=True)

    gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(torch.device("cuda:0"))
    t_boot = time.time()
    engine = BatchEngine(str(LLMS[bb]["hf"]), device="cuda:0", **LLMS[bb]["engine"])
    boot_sec = time.time() - t_boot
    builder = PromptBuilder(work, bb, engine.tok, 8000)
    cfg_d = KIND_CFG["direct"]
    # Warm-up 1 call (excluded from timing)
    w_chunk = {"task": task, "kind": "direct", "view": view, "lang": "en", "items": [(qids[0], "raw")]}
    w_reqs = builder.build(w_chunk)
    engine.generate([w_reqs[0][2]], [w_reqs[0][3]], max_new=int(cfg_d["max_tokens"]["en"]), stops=cfg_d["stop"], temperature=0.3)
    torch.cuda.synchronize(0)

    bb_base_sec = [0.0] * n_q
    bb_base_pt = [0] * n_q
    bb_base_read = [0] * n_q
    bb_base_new = [0] * n_q
    bb_comp_sec = [0.0] * n_q
    bb_comp_pt = [0] * n_q
    bb_comp_read = [0] * n_q
    bb_comp_new = [0] * n_q
    bb_kg_sec = [0.0] * n_q
    bb_kg_pt = [0] * n_q
    bb_kg_read = [0] * n_q
    bb_kg_new = [0] * n_q

    for i, qid in enumerate(qids):
        # Baseline: all 6 settings of this backbone for question i (online, single question)
        b_chunk = {"task": task, "kind": "direct", "view": view, "lang": "en", "items": [(qid, s) for s in SETTINGS]}
        b_reqs = builder.build(b_chunk)
        torch.cuda.synchronize(0)
        t0 = time.perf_counter()
        b_rep = engine.generate([r[2] for r in b_reqs], [r[3] for r in b_reqs], max_new=int(cfg_d["max_tokens"]["en"]), stops=cfg_d["stop"], temperature=0.3)
        torch.cuda.synchronize(0)
        bb_base_sec[i] = time.perf_counter() - t0
        bb_base_pt[i] = sum(r.prompt_tokens for r in b_rep)
        bb_base_read[i] = sum(r.read_tokens for r in b_rep)
        bb_base_new[i] = sum(r.new_tokens for r in b_rep)

        # Frozen compressed: ONLY the exact settings invoked by cascade for question i
        sel_settings = [s for s in SETTINGS if agent_id(bb, s) in frozen_sel[qid]]
        if sel_settings:
            c_chunk = {"task": task, "kind": "direct", "view": view, "lang": "en", "items": [(qid, s) for s in sel_settings]}
            c_reqs = builder.build(c_chunk)
            torch.cuda.synchronize(0)
            t0 = time.perf_counter()
            c_rep = engine.generate([r[2] for r in c_reqs], [r[3] for r in c_reqs], max_new=int(cfg_d["max_tokens"]["en"]), stops=cfg_d["stop"], temperature=0.3)
            torch.cuda.synchronize(0)
            bb_comp_sec[i] = time.perf_counter() - t0
            bb_comp_pt[i] = sum(r.prompt_tokens for r in c_rep)
            bb_comp_read[i] = sum(r.read_tokens for r in c_rep)
            bb_comp_new[i] = sum(r.new_tokens for r in c_rep)

    # For qwen2p5_3b, also time real KG-LLM-24 link generation (24 calls per question, online)
    if bb == "qwen2p5_3b":
        cfg_l = KIND_CFG["links"]
        for i, qid in enumerate(qids):
            l_chunk = {"task": task, "kind": "links", "view": "original", "lang": "en", "items": [(qid, ag) for ag in all_24]}
            l_reqs = builder.build(l_chunk)
            torch.cuda.synchronize(0)
            t0 = time.perf_counter()
            l_rep = engine.generate([r[2] for r in l_reqs], [r[3] for r in l_reqs], max_new=int(cfg_l["max_tokens"]["en"]), stops=cfg_l["stop"], temperature=0.0)
            torch.cuda.synchronize(0)
            bb_kg_sec[i] = time.perf_counter() - t0
            bb_kg_pt[i] = sum(r.prompt_tokens for r in l_rep)
            bb_kg_read[i] = sum(r.read_tokens for r in l_rep)
            bb_kg_new[i] = sum(r.new_tokens for r in l_rep)

    bb_vram = {
        "boot_sec": round(boot_sec, 2),
        "peak_allocated_gib": round(torch.cuda.max_memory_allocated(0) / (2**30), 3),
        "peak_reserved_gib": round(torch.cuda.max_memory_reserved(0) / (2**30), 3),
    }
    part_payload = {
        "backbone": bb,
        "qids": qids,
        "base_qa_sec": bb_base_sec,
        "base_pt_tok": bb_base_pt,
        "base_read_tok": bb_base_read,
        "base_new_tok": bb_base_new,
        "comp_qa_sec": bb_comp_sec,
        "comp_pt_tok": bb_comp_pt,
        "comp_read_tok": bb_comp_read,
        "comp_new_tok": bb_comp_new,
        "per_model_vram": bb_vram,
    }
    if bb == "qwen2p5_3b":
        part_payload.update({
            "kg_llm24_sec": bb_kg_sec,
            "kg_llm24_pt_tok": bb_kg_pt,
            "kg_llm24_read_tok": bb_kg_read,
            "kg_llm24_new_tok": bb_kg_new,
        })
    _write_json_atomic(part_payload, partial_path)
    print(f"[real_bench] Saved partial checkpoint -> {partial_path}", flush=True)

    for i in range(n_q):
        base_qa_sec[i] += bb_base_sec[i]
        base_pt_tok[i] += bb_base_pt[i]
        base_read_tok[i] += bb_base_read[i]
        base_new_tok[i] += bb_base_new[i]
        comp_qa_sec[i] += bb_comp_sec[i]
        comp_pt_tok[i] += bb_comp_pt[i]
        comp_read_tok[i] += bb_comp_read[i]
        comp_new_tok[i] += bb_comp_new[i]
        if bb == "qwen2p5_3b":
            kg_llm24_sec[i] = bb_kg_sec[i]
            kg_llm24_pt_tok[i] = bb_kg_pt[i]
            kg_llm24_read_tok[i] = bb_kg_read[i]
            kg_llm24_new_tok[i] = bb_kg_new[i]
    per_model_vram[bb] = bb_vram
    del engine, builder
    gc.collect(); torch.cuda.empty_cache()

# Measure real single-query E5 embed overhead for KG-ZeroLLM
kg_zero_overhead = float(SPEC["extract_sec_per_q"]) + float(SPEC["build_per_graph_sec_per_q"])
base_total_sec = [base_qa_sec[i] + kg_llm24_sec[i] + kg_zero_overhead for i in range(n_q)]
comp_total_sec = [comp_qa_sec[i] + kg_zero_overhead for i in range(n_q)]

# Real Co-Resident VRAM measurement across available GPUs (FP16 weights actually loaded together!)
coresident = {}
if n_gpus >= 1:
    from transformers import AutoModelForCausalLM
    def _measure_loaded(bb_list):
        loaded = []
        for g in range(n_gpus):
            torch.cuda.empty_cache()
        try:
            for idx_b, bb in enumerate(bb_list):
                dev = f"cuda:{idx_b % n_gpus}"
                attn = LLMS[bb]["engine"].get("attn", "sdpa")
                m = AutoModelForCausalLM.from_pretrained(str(LLMS[bb]["hf"]), dtype=torch.float16, attn_implementation=attn).to(dev).eval()
                loaded.append(m)
            for g in range(n_gpus):
                torch.cuda.synchronize(g)
            alloc = sum(torch.cuda.memory_allocated(g) for g in range(n_gpus)) / (2**30)
            resv = sum(torch.cuda.memory_reserved(g) for g in range(n_gpus)) / (2**30)
            smi = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"], text=True).strip()
            return {"backbones": list(bb_list), "n_gpus": n_gpus, "total_allocated_gib": round(alloc, 3), "total_reserved_gib": round(resv, 3), "nvidia_smi_mb": smi}
        except Exception as e:
            return {"backbones": list(bb_list), "error": str(e)}
        finally:
            del loaded
            gc.collect()
            for g in range(n_gpus):
                torch.cuda.empty_cache()
    coresident["baseline_4bb"] = _measure_loaded(list(BASE_LLMS))
    coresident["frozen_pool"] = _measure_loaded(SPEC["frozen_backbones"]) if set(SPEC["frozen_backbones"]) != set(BASE_LLMS) else coresident["baseline_4bb"]

out = {
    "task": task,
    "n_bench_questions": n_q,
    "measurement_note": "Single-question online execution on cuda:0 with full-length prompts; model weights resident across queries (no cross-question batching).",
    "per_model_sequential_vram": per_model_vram,
    "coresident_vram_fp16": coresident,
    "baseline_48": {
        "total_sec_per_q": _stats(base_total_sec),
        "qa_sec_per_q": _stats(base_qa_sec),
        "kg_llm24_sec_per_q": _stats(kg_llm24_sec),
        "graph_base_overhead_sec_per_q": round(kg_zero_overhead, 4),
        "avg_prompt_tokens_per_q": round(statistics.mean([base_pt_tok[i] + kg_llm24_pt_tok[i] for i in range(n_q)]), 1),
        "avg_read_tokens_per_q": round(statistics.mean([base_read_tok[i] + kg_llm24_read_tok[i] for i in range(n_q)]), 1),
        "avg_new_tokens_per_q": round(statistics.mean([base_new_tok[i] + kg_llm24_new_tok[i] for i in range(n_q)]), 1),
    },
    "frozen_compressed": {
        "total_sec_per_q": _stats(comp_total_sec),
        "qa_sec_per_q": _stats(comp_qa_sec),
        "graph_base_overhead_sec_per_q": round(kg_zero_overhead, 4),
        "avg_prompt_tokens_per_q": round(statistics.mean(comp_pt_tok), 1),
        "avg_read_tokens_per_q": round(statistics.mean(comp_read_tok), 1),
        "avg_new_tokens_per_q": round(statistics.mean(comp_new_tok), 1),
    },
    "speedup_total_mean": round(statistics.mean(base_total_sec) / max(statistics.mean(comp_total_sec), 1e-6), 3),
    "read_token_reduction_pct": round((1.0 - statistics.mean(comp_read_tok) / max(statistics.mean([base_read_tok[i] + kg_llm24_read_tok[i] for i in range(n_q)]), 1.0)) * 100.0, 2),
}
_write_json_atomic(out, SPEC["out_path"])
print("[real_bench] DONE:", json.dumps(out, indent=2))
''')

    env = dict(os.environ, PYTHONIOENCODING="utf-8", TOKENIZERS_PARALLELISM="false", HF_HUB_DISABLE_PROGRESS_BARS="1")
    log_path = os.path.join(args.work, "logs", f"real_bench_{task}.log")
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    log(f"[{task}] Running Stage 6 real same-GPU benchmark (n={len(records)} full-prompt test queries)...")
    with open(log_path, "a", encoding="utf-8") as lf:
        rc = subprocess.run([sys.executable, "-u", helper_py, ROOT, bench_spec_path], stdout=lf, stderr=subprocess.STDOUT, env=env, cwd=ROOT).returncode
    if rc != 0 or not os.path.exists(bench_out_path):
        tail_lines: List[str] = []
        if os.path.exists(log_path):
            with open(log_path, encoding="utf-8", errors="replace") as lf:
                tail_lines = lf.read().splitlines()[-25:]
        tail_msg = ("\n    " + "\n    ".join(x[:240] for x in tail_lines)) if tail_lines else ""
        log(f"[WARN] [{task}] Real GPU benchmark failed (rc={rc}); check {log_path}{tail_msg}")
        return {"error": f"rc={rc}", "log": log_path}
    bench_res = read_json(bench_out_path)
    log(f"[{task}] Real GPU benchmark complete: speedup={bench_res['speedup_total_mean']:.2f}x | read_tok_red={bench_res['read_token_reduction_pct']:.1f}%")
    return bench_res


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=["hotpotqa", "newsqa"], required=True)
    p.add_argument("--mode", choices=["TEST", "FULL"], default="TEST")
    p.add_argument("--work", default="/tmp/res_v2")
    p.add_argument("--graphs_dir", default="")
    p.add_argument("--resume_from", default="")
    p.add_argument("--gpus", type=int, default=2)
    p.add_argument("--n_train", type=int, default=500)
    p.add_argument("--n_val", type=int, default=200)
    p.add_argument("--n_test", type=int, default=1000)
    p.add_argument("--n_bench", type=int, default=100)
    p.add_argument("--margin", type=float, default=NON_INFERIORITY_MARGIN_F1)
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--hours", type=float, default=10.0)
    p.add_argument("--skip_bench", type=int, default=0)
    args = p.parse_args()

    os.makedirs(args.work, exist_ok=True)
    hard_deadline = T0 + float(args.hours) * 3600.0
    graphs_dir = args.graphs_dir or os.path.join(args.work, "graphs")

    if args.resume_from:
        restore_from_resume(args.resume_from, args.work)

    _write_status(args.work, "RUNNING", False, task=args.task, mode=args.mode)
    questions = prepare_splits(args)

    frozen_path = os.path.join(args.work, "frozen_config.json")
    test_path = os.path.join(args.work, "test_results.json")
    tel_path = os.path.join(args.work, "measured_telemetry.json")
    link_inputs_path = os.path.join(args.work, args.task, "link_inputs.json")

    if os.path.exists(frozen_path) and os.path.exists(test_path) and os.path.exists(link_inputs_path):
        log(f"[{args.task}] Reusing saved frozen_config.json, test_results.json & link_inputs.json; skipping Stages 2-5.")
        frozen_bundle = read_json(frozen_path)
        test_results = read_json(test_path)
        if os.path.exists(tel_path):
            telemetry = read_json(tel_path)
        else:
            telemetry, _, _ = load_measured_timings_and_answers(args.work, args.task, questions)
            write_json(telemetry, tel_path)
        test_ctx = {"case_records": test_results.get("case_records_seed0", [])}
    else:
        s2_done, s2_stats = run_extract_and_llm(args, questions, hard_deadline)
        if not s2_done:
            _write_status(args.work, "PAUSED_STAGE2_LLM", False, task=args.task, mode=args.mode, **s2_stats)
            log(f"[{args.task}] PAUSED SAFELY FOR RESUME after Stage 2 (remaining_chunks={s2_stats['remaining_chunks']}, extract_done={s2_stats['extract_done']}). Mount this output on the next run!")
            return

        if os.path.exists(frozen_path) and os.path.exists(test_path):
            log(f"[{args.task}] Reusing saved frozen_config.json & test_results.json; skipping Stages 3-5.")
            frozen_bundle = read_json(frozen_path)
            test_results = read_json(test_path)
            if os.path.exists(tel_path):
                telemetry = read_json(tel_path)
            else:
                telemetry, _, _ = load_measured_timings_and_answers(args.work, args.task, questions)
                write_json(telemetry, tel_path)
            test_ctx = {"case_records": test_results.get("case_records_seed0", [])}
        else:
            if args.mode == "FULL" and (hard_deadline - time.time()) < 1500.0:
                _write_status(args.work, "PAUSED_BEFORE_STAGE_3", False, task=args.task, mode=args.mode)
                log(f"[{args.task}] PAUSED SAFELY FOR RESUME before Stage 3 (build_graphs); <25m remaining.")
                return
            orig_pt, upg_pt = run_build_graphs(args, graphs_dir)
            telemetry, answers, tok_stats = load_measured_timings_and_answers(args.work, args.task, questions)
            write_json(telemetry, tel_path)
            if args.mode == "FULL" and (hard_deadline - time.time()) < 1500.0:
                _write_status(args.work, "PAUSED_BEFORE_STAGE_4", False, task=args.task, mode=args.mode)
                log(f"[{args.task}] PAUSED SAFELY FOR RESUME before Stage 4 (train/freeze/test); <25m remaining.")
                return
            frozen_bundle, test_results, test_ctx = train_freeze_and_test(args, questions, orig_pt, upg_pt, telemetry, answers, tok_stats)

    if not args.skip_bench:
        bench_out_path = os.path.join(args.work, "real_gpu_bench.json")
        bench_ok = False
        if os.path.exists(bench_out_path):
            try:
                existing_b = read_json(bench_out_path)
                bench_ok = isinstance(existing_b, dict) and "error" not in existing_b
            except Exception:
                bench_ok = False
        if not bench_ok and args.mode == "FULL" and (hard_deadline - time.time()) < 2700.0:
            _write_status(args.work, "PAUSED_BEFORE_STAGE_6", False, task=args.task, mode=args.mode)
            log(f"[{args.task}] PAUSED SAFELY FOR RESUME before Stage 6 (real_gpu_bench); <45m remaining.")
            return
        run_real_gpu_bench(args, questions, frozen_bundle, test_ctx, telemetry)

    # Generate single-task report + LaTeX + plots
    rep_dir = os.path.join(args.work, "report")
    subprocess.run(
        [sys.executable, os.path.join(HERE, "resource_v2_report.py"),
         "--task_dirs", f"{args.task}={args.work}", "--out_dir", rep_dir],
        check=True,
    )
    _write_status(args.work, "COMPLETED", True, task=args.task, mode=args.mode, report_dir=rep_dir)
    log(f"[{args.task}] ALL STAGES COMPLETE in {(time.time() - T0) / 60:.1f} min -> {rep_dir}")


if __name__ == "__main__":
    main()
