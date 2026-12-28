# -*- coding: utf-8 -*-
"""
Shared utilities for the LM01 Large-4 Two-Axis experiment suite (`validation` ONLY).

Hard guardrails:
  - Defaults strictly to `split="validation"` and raises unless explicitly overridden.
  - Paired cluster bootstrap 95% CI over `group` (reading passage).
  - Always exposes `is_yesno` flags so ViMQA is reported on BOTH `All` and `Non-Yes/No`.
  - Supports real per-backbone latency from `telemetry_large4.json` (or proxy fallback).
"""
from __future__ import annotations

import json
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
IMP_ROOT = REPO_ROOT / "improved"
CONT_ROOT = REPO_ROOT / "upgrades" / "continual"
TWO_ROOT = REPO_ROOT / "upgrades" / "two_agent"
for _p in (str(IMP_ROOT), str(IMP_ROOT / "scripts"), str(CONT_ROOT), str(TWO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from agentrouter_train.batch_prompts import is_vi_yes_no_question, normalize_vi_yes_no  # noqa: E402
from agentrouter_train.routing_utils import (  # noqa: E402
    INVALID_VOTE_ANSWERS,
    LARGE4_BACKBONES,
    load_backbone_latencies,
    parse_backbone_role,
)
from agentrouter_train.text_utils import canon_for_match, exact_match, f1_score, normalize_space  # noqa: E402

TASKS: Tuple[str, ...] = ("hotpotqa", "newsqa", "vimqa", "viquad")
TASK_LANG: Dict[str, str] = {"hotpotqa": "en", "newsqa": "en", "vimqa": "vi", "viquad": "vi"}
VLLM3_BACKBONES: Tuple[str, ...] = ("qwen2p5_7b", "llama3_8b", "gpt_oss_20b")
STRAT_ORDER: Tuple[str, ...] = ("raw", "cot", "sc", "react_reflect", "mad", "summary")
TASK_BUDGET: Dict[str, int] = {"hotpotqa": 4000, "newsqa": 4000, "vimqa": 4000, "viquad": 4000}

_EN_YN_RE = re.compile(
    r"^\s*(?:is|are|was|were|do|does|did|has|have|had|can|could|will|would)\b",
    re.I,
)


def detect_yesno(question: str, task: str) -> bool:
    if task == "vimqa":
        return is_vi_yes_no_question(question)
    if task == "viquad":
        return is_vi_yes_no_question(question)
    q = normalize_space(question).lower()
    return bool(_EN_YN_RE.search(q)) and " or " not in q


def clean_ans(ans: str, question: str, task: str) -> str:
    txt = str(ans or "")
    return normalize_vi_yes_no(txt, question) if task == "vimqa" else txt


def agent_id(llm: str, prompt: str) -> str:
    return f"BACKBONE::{llm}::AGENT::{prompt}"


def boot_ci(diff: Sequence[float], groups: Sequence[str], n: int = 4000, seed: int = 0) -> List[float]:
    """Paired cluster bootstrap 95% CI in percentage points (mean, lo, hi)."""
    arr = np.asarray(diff, dtype=np.float64) * 100.0
    if len(arr) == 0:
        return [0.0, 0.0, 0.0]
    ids: Dict[str, int] = {}
    g_idx = []
    for g in groups:
        key = str(g)
        if key not in ids:
            ids[key] = len(ids)
        g_idx.append(ids[key])
    g_arr = np.asarray(g_idx, dtype=np.int64)
    n_g = len(ids)
    sums = np.bincount(g_arr, weights=arr, minlength=n_g)
    cnts = np.bincount(g_arr, minlength=n_g).astype(np.float64)
    if n_g <= 1:
        m = float(arr.mean())
        return [round(m, 2), round(m, 2), round(m, 2)]
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, n_g, size=(n, n_g))
    boot_m = sums[pick].sum(axis=1) / np.maximum(cnts[pick].sum(axis=1), 1.0)
    return [
        round(float(arr.mean()), 2),
        round(float(np.percentile(boot_m, 2.5)), 2),
        round(float(np.percentile(boot_m, 97.5)), 2),
    ]


def fmt_ci(ci: Sequence[float]) -> str:
    return f"{ci[0]:+.2f} [{ci[1]:+.2f}; {ci[2]:+.2f}]"


def pct(vals: Sequence[float]) -> float:
    return round(100.0 * float(np.mean(vals)), 2) if len(vals) else 0.0


def score_arrays(preds: Sequence[str], golds: Sequence[str]) -> Tuple[np.ndarray, np.ndarray]:
    f1 = np.array([f1_score(p, g) for p, g in zip(preds, golds)], dtype=np.float64)
    em = np.array([float(exact_match(p, g)) for p, g in zip(preds, golds)], dtype=np.float64)
    return f1, em


def summarize_scores(
    f1: np.ndarray,
    em: np.ndarray,
    is_yesno: np.ndarray,
    task: str,
    ref_f1: Optional[np.ndarray] = None,
    groups: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    out: Dict[str, Any] = {"f1": pct(f1), "em": pct(em), "n": int(len(f1))}
    if ref_f1 is not None and groups is not None:
        out["diff_ci"] = boot_ci(f1 - ref_f1, groups)
    if task == "vimqa" and len(is_yesno) == len(f1):
        mask_n = ~is_yesno
        mask_y = is_yesno
        if mask_n.any():
            out["non_yesno"] = {"f1": pct(f1[mask_n]), "em": pct(em[mask_n]), "n": int(mask_n.sum())}
            if ref_f1 is not None and groups is not None:
                gn = [g for g, keep in zip(groups, mask_n) if keep]
                out["non_yesno"]["diff_ci"] = boot_ci((f1 - ref_f1)[mask_n], gn)
        if mask_y.any():
            out["yesno"] = {"f1": pct(f1[mask_y]), "em": pct(em[mask_y]), "n": int(mask_y.sum())}
    return out


def mbr_pick(
    answers: Sequence[str],
    weights: Optional[Sequence[float]] = None,
    exact_bonus: float = 0.08,
    len_penalty: float = 0.015,
    is_yesno: bool = False,
) -> str:
    """Zero-train Minimum-Bayes-Risk (Expected F1) answer aggregation."""
    buckets: Dict[str, float] = defaultdict(float)
    raw_map: Dict[str, List[str]] = defaultdict(list)
    for idx, ans in enumerate(answers):
        txt = str(ans or "").strip()
        key = canon_for_match(txt)
        if not key or key in INVALID_VOTE_ANSWERS:
            continue
        w = 1.0 if weights is None else max(0.0, float(weights[idx]))
        buckets[key] += w
        raw_map[key].append(txt)
    if not buckets:
        return ""
    keys = list(buckets.keys())
    if len(keys) == 1:
        return Counter(raw_map[keys[0]]).most_common(1)[0][0]
    tot = sum(buckets.values())
    norm_w = {k: (buckets[k] / tot if tot > 1e-12 else 1.0 / len(keys)) for k in keys}
    word_lens = {k: max(1, len(k.split())) for k in keys}
    avg_len = sum(norm_w[k] * word_lens[k] for k in keys)

    def _sim(a: str, b: str) -> float:
        if a == b:
            return 1.0
        if is_yesno:
            return 1.0 if a == b else 0.0
        return f1_score(a, b)

    best_k = keys[0]
    best_s = -1e18
    for ki in keys:
        sc = 0.0
        for kj in keys:
            s = _sim(ki, kj) + (exact_bonus if ki == kj else 0.0)
            sc += norm_w[kj] * s
        sc -= len_penalty * max(0.0, float(word_lens[ki]) - avg_len)
        if (sc > best_s + 1e-12) or (abs(sc - best_s) <= 1e-12 and norm_w[ki] > norm_w[best_k] + 1e-12):
            best_s = sc
            best_k = ki
    return Counter(raw_map[best_k]).most_common(1)[0][0]


def majority_vote_pick(answers: Sequence[str], weights: Optional[Sequence[float]] = None) -> str:
    buckets: Dict[str, float] = defaultdict(float)
    raw_map: Dict[str, List[str]] = defaultdict(list)
    for idx, ans in enumerate(answers):
        txt = str(ans or "").strip()
        key = canon_for_match(txt)
        if not key or key in INVALID_VOTE_ANSWERS:
            continue
        w = 1.0 if weights is None else max(0.0, float(weights[idx]))
        buckets[key] += w
        raw_map[key].append(txt)
    if not buckets:
        return ""
    best_k = max(buckets.items(), key=lambda kv: (kv[1], len(raw_map[kv[0]])))[0]
    return Counter(raw_map[best_k]).most_common(1)[0][0]


def load_task_bundle(
    task: str,
    repo_root: Path = REPO_ROOT,
    split: str = "validation",
    limit: int = 0,
    include_qwen9b: bool = True,
) -> Dict[str, Any]:
    """Load locked paper_models answers, questions, gold, folds, and optional Qwen3.5-9B (`validation` ONLY)."""
    if split != "validation":
        raise ValueError(f"Refusing split={split!r}: use `load_task_bundle_split(..., allow_test=True)` for Step 4B single-shot test!")
    return load_task_bundle_split(
        task=task,
        repo_root=repo_root,
        split="validation",
        allow_test=False,
        limit=limit,
        include_qwen9b=include_qwen9b,
    )


def load_task_bundle_split(
    task: str,
    repo_root: Path = REPO_ROOT,
    split: str = "validation",
    allow_test: bool = False,
    models: Optional[Sequence[str]] = None,
    prompts: Optional[Sequence[str]] = None,
    limit: int = 0,
    include_qwen9b: bool = True,
) -> Dict[str, Any]:
    """Load paper_models answers, questions, gold, folds (if validation), logprobs (if present), and optional Qwen3.5-9B."""
    import pandas as pd

    if split == "test" and not allow_test:
        raise ValueError("Refusing to load `test` split without `allow_test=True` (Freeze Gate guardrail)!")

    ans_dir = repo_root / "data" / "llm_answers" / "paper_models" / split / task
    q_dir = repo_root / "data" / "questions" / split / task

    ans_df = pd.read_parquet(ans_dir / "agent_answers.parquet")
    q_df = pd.read_parquet(q_dir / "questions.parquet")
    g_df = pd.read_parquet(q_dir / "gold.parquet")
    if "fold" in q_df.columns:
        q_df = q_df.drop(columns=["fold"])
    df = q_df.merge(g_df, on="qid")
    folds_path = ans_dir / "folds.csv"
    if split == "validation" and folds_path.exists():
        folds_df = pd.read_csv(folds_path)
        df = df.merge(folds_df[["qid", "fold"]], on="qid")
    else:
        df["fold"] = 0

    wanted = set(ans_df["qid"].astype(str))
    df = df[df["qid"].astype(str).isin(wanted)].sort_values("qid").reset_index(drop=True)
    if len(df) != len(wanted):
        raise RuntimeError(f"{split}/{task}: expected {len(wanted)} questions, found {len(df)}")
    if limit and limit > 0:
        df = df.iloc[:limit].reset_index(drop=True)

    qids = df["qid"].astype(str).tolist()
    questions = [str(x or "") for x in df["question"].tolist()]
    contexts = [str(x or "") for x in df["context"].tolist()]
    readings = [str(x or c) for x, c in zip(df["reading"].tolist() if "reading" in df.columns else contexts, contexts)]
    groups = [str(x) for x in df["group"].tolist()] if "group" in df.columns else list(qids)
    folds = df["fold"].astype(int).to_numpy()
    is_yesno = np.array([detect_yesno(q, task) for q in questions], dtype=bool)
    golds = [clean_ans(g, q, task) for g, q in zip(df["gold"].tolist(), questions)]

    q_items = [
        {"qid": qid, "question": q, "context": c, "reading": r, "gold": g, "group": gr, "fold": int(f), "is_yesno": bool(yn)}
        for qid, q, c, r, g, gr, f, yn in zip(qids, questions, contexts, readings, golds, groups, folds, is_yesno)
    ]

    ans_lookup: Dict[Tuple[str, str, str], str] = {}
    tok_lookup: Dict[Tuple[str, str, str], Tuple[int, int, bool]] = {}
    lp_lookup: Dict[Tuple[str, str, str], Tuple[float, float]] = {}
    has_lp = "mean_logprob" in ans_df.columns
    avail_llms = [m for m in LARGE4_BACKBONES if m in set(ans_df["llm"].astype(str).unique().tolist())]
    use_llms = [m for m in models if m in avail_llms] if models is not None else avail_llms
    prompts_avail = sorted(p for p in ans_df["prompt"].astype(str).unique().tolist() if p != "reason")
    if prompts is not None:
        prompts_avail = [p for p in prompts if p in prompts_avail]

    for row in ans_df.itertuples(index=False):
        qid = str(row.qid)
        llm = str(row.llm)
        pr = str(row.prompt)
        if pr == "reason":
            continue
        ans_lookup[(qid, llm, pr)] = str(row.answer if row.answer is not None else "")
        tok_lookup[(qid, llm, pr)] = (
            int(getattr(row, "tokens_in", 0) or 0),
            int(getattr(row, "tokens_out", 0) or 0),
            bool(getattr(row, "cut_off", False)),
        )
        if has_lp:
            mlp = getattr(row, "mean_logprob", float("nan"))
            mmg = getattr(row, "mean_margin", float("nan"))
            lp_lookup[(qid, llm, pr)] = (float(mlp) if mlp is not None else float("nan"), float(mmg) if mmg is not None else float("nan"))

    matrix: Dict[str, List[str]] = {}
    tokens_in: Dict[str, np.ndarray] = {}
    tokens_out: Dict[str, np.ndarray] = {}
    cut_off: Dict[str, np.ndarray] = {}
    mean_logprob: Dict[str, np.ndarray] = {}
    mean_margin: Dict[str, np.ndarray] = {}
    q_map = dict(zip(qids, questions))
    for llm in use_llms:
        for pr in prompts_avail:
            aid = agent_id(llm, pr)
            matrix[aid] = [clean_ans(ans_lookup.get((qid, llm, pr), ""), q_map[qid], task) for qid in qids]
            ti = [tok_lookup.get((qid, llm, pr), (0, 0, False))[0] for qid in qids]
            to = [tok_lookup.get((qid, llm, pr), (0, 0, False))[1] for qid in qids]
            co = [tok_lookup.get((qid, llm, pr), (0, 0, False))[2] for qid in qids]
            tokens_in[aid] = np.array(ti, dtype=np.int32)
            tokens_out[aid] = np.array(to, dtype=np.int32)
            cut_off[aid] = np.array(co, dtype=bool)
            if has_lp:
                mean_logprob[aid] = np.array([lp_lookup.get((qid, llm, pr), (float("nan"), float("nan")))[0] for qid in qids], dtype=np.float64)
                mean_margin[aid] = np.array([lp_lookup.get((qid, llm, pr), (float("nan"), float("nan")))[1] for qid in qids], dtype=np.float64)

    audit_by_llm: Dict[str, Any] = {}
    for llm in use_llms:
        miss = sum((qid, llm, pr) not in ans_lookup for qid in qids for pr in prompts_avail)
        empties = sum(
            (canon_for_match(matrix[agent_id(llm, pr)][i]) in INVALID_VOTE_ANSWERS)
            for pr in prompts_avail
            for i in range(len(qids))
        )
        cuts = sum(int(cut_off[agent_id(llm, pr)].sum()) for pr in prompts_avail)
        mean_tin = float(np.mean([tokens_in[agent_id(llm, pr)].mean() for pr in prompts_avail])) if prompts_avail else 0.0
        mean_tout = float(np.mean([tokens_out[agent_id(llm, pr)].mean() for pr in prompts_avail])) if prompts_avail else 0.0
        rec_a: Dict[str, Any] = {
            "expected": len(qids) * len(prompts_avail),
            "missing": int(miss),
            "empty_or_invalid": int(empties),
            "cut_off": int(cuts),
            "mean_tokens_in": round(mean_tin, 1),
            "mean_tokens_out": round(mean_tout, 1),
        }
        if has_lp and prompts_avail:
            all_lp = np.concatenate([mean_logprob[agent_id(llm, pr)] for pr in prompts_avail])
            valid_lp = all_lp[~np.isnan(all_lp)]
            rec_a["logprob_coverage_pct"] = round(100.0 * len(valid_lp) / max(len(all_lp), 1), 1)
            rec_a["mean_logprob"] = round(float(valid_lp.mean()), 4) if len(valid_lp) else None
        audit_by_llm[llm] = rec_a

    qwen9b: Dict[str, Any] = {"available": False, "prompts": [], "matrix": {}, "tokens_in": {}, "tokens_out": {}, "audit": {}}
    if include_qwen9b:
        big_path = repo_root / "data" / "llm_answers" / split / task / "large_llm_answers.parquet"
        if big_path.exists():
            big_df = pd.read_parquet(big_path)
            b_prompts = sorted(big_df["prompt"].astype(str).unique().tolist())
            b_lookup: Dict[Tuple[str, str], Tuple[str, int, int]] = {}
            for row in big_df.itertuples(index=False):
                b_lookup[(str(row.qid), str(row.prompt))] = (
                    str(row.answer if row.answer is not None else ""),
                    int(getattr(row, "tokens_in", 0) or 0),
                    int(getattr(row, "tokens_out", 0) or 0),
                )
            qwen9b["available"] = True
            qwen9b["prompts"] = b_prompts
            for bp in b_prompts:
                aid = agent_id("qwen3p5_9b", bp)
                preds = [clean_ans(b_lookup.get((qid, bp), ("", 0, 0))[0], q_map[qid], task) for qid in qids]
                ti = [b_lookup.get((qid, bp), ("", 0, 0))[1] for qid in qids]
                to = [b_lookup.get((qid, bp), ("", 0, 0))[2] for qid in qids]
                qwen9b["matrix"][aid] = preds
                qwen9b["tokens_in"][aid] = np.array(ti, dtype=np.int32)
                qwen9b["tokens_out"][aid] = np.array(to, dtype=np.int32)
                miss = sum((qid, bp) not in b_lookup for qid in qids)
                emp = sum(canon_for_match(x) in INVALID_VOTE_ANSWERS for x in preds)
                qwen9b["audit"][bp] = {"missing": int(miss), "empty_or_invalid": int(emp), "mean_tin": round(float(np.mean(ti)), 1), "mean_tout": round(float(np.mean(to)), 1)}

    yn_yes_share = 0.0
    if is_yesno.any():
        yn_yes_share = round(100.0 * float(np.mean([canon_for_match(g) in ("đúng", "có", "yes") for g, y in zip(golds, is_yesno) if y])), 2)

    return {
        "task": task,
        "split": split,
        "lang": TASK_LANG[task],
        "n": len(qids),
        "qids": qids,
        "questions": q_items,
        "golds": golds,
        "groups": groups,
        "folds": folds,
        "is_yesno": is_yesno,
        "llms": use_llms,
        "prompts": prompts_avail,
        "matrix": matrix,
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "cut_off": cut_off,
        "mean_logprob": mean_logprob,
        "mean_margin": mean_margin,
        "qwen9b": qwen9b,
        "audit": {
            "n_questions": len(qids),
            "n_groups": len(set(groups)),
            "yesno_count": int(is_yesno.sum()),
            "yesno_share_pct": round(100.0 * float(is_yesno.mean()), 2),
            "yes_label_share_within_yesno_pct": yn_yes_share,
            "llms": use_llms,
            "prompts": prompts_avail,
            "has_logprobs": has_lp,
            "by_llm": audit_by_llm,
            "qwen9b": qwen9b["audit"],
        },
    }


def write_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=float)
