# -*- coding: utf-8 -*-
"""
Pure-Python adaptive inference, candidate pool building, and strict validation-only
configuration freezing for Resource-Efficient AgentRouter v2.

Zero dependency on torch/numpy so unit tests run locally.
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

from agentrouter_train.text_utils import canon_for_match, f1_score

# Mirror INVALID_VOTE_ANSWERS without pulling numpy via routing_utils.py
INVALID_ANSWERS = {
    "",
    "no answer",
    "unanswerable",
    "none",
    "null",
    "n/a",
    "unknown",
    "không có câu trả lời",
    "không xác định",
    "không thể trả lời",
}


def parse_bb_role(agent_id: str) -> Tuple[str, str]:
    m = re.match(r"^BACKBONE::(.+?)::AGENT::(.+)$", str(agent_id or ""), flags=re.I)
    if m:
        return m.group(1).strip().lower(), m.group(2).strip().lower()
    return "unknown", str(agent_id or "").strip().lower()


def build_candidate_pools(
    agent_names: Sequence[str],
    measured_bb_sec: Dict[str, float],
) -> Dict[str, List[str]]:
    """
    Build clean rectangular candidate pools using MEASURED per-backbone latency
    (from `llm_timing.jsonl` on the active engine) to identify the slowest backbone.
    """
    bbs = sorted({parse_bb_role(a)[0] for a in agent_names})
    if not bbs:
        raise ValueError("Empty agent_names.")

    # Rank backbones from fastest to slowest by real measured latency
    bbs_by_speed = sorted(bbs, key=lambda b: float(measured_bb_sec.get(b, 1e9)))
    fast3 = set(bbs_by_speed[: max(1, len(bbs_by_speed) - 1)])

    roles_4 = {"raw", "cot", "sc", "react_reflect"}
    roles_2 = {"raw", "cot"}

    pools: Dict[str, List[str]] = {
        "P24_full": list(agent_names),
        "P18_drop_slowest": [a for a in agent_names if parse_bb_role(a)[0] in fast3],
        "P16_4x4": [a for a in agent_names if parse_bb_role(a)[1] in roles_4],
        "P12_fast3x4": [
            a for a in agent_names
            if parse_bb_role(a)[0] in fast3 and parse_bb_role(a)[1] in roles_4
        ],
        "P8_4x2": [a for a in agent_names if parse_bb_role(a)[1] in roles_2],
        "P6_fast3x2": [
            a for a in agent_names
            if parse_bb_role(a)[0] in fast3 and parse_bb_role(a)[1] in roles_2
        ],
    }
    return {k: v for k, v in pools.items() if v}


def normalized_costs_from_measured(
    agent_names: Sequence[str],
    measured_agent_sec: Dict[str, float],
) -> List[float]:
    vals = [max(1e-6, float(measured_agent_sec.get(a, 0.5))) for a in agent_names]
    mx = max(vals) if vals else 1.0
    return [v / max(mx, 1e-9) for v in vals]


def order_agents_cost_diverse(
    agent_names: Sequence[str],
    probs: Sequence[float],
    bb_costs_norm: Optional[Sequence[float]] = None,
    diversity_alpha: float = 0.45,
    cost_beta: float = 0.0,
) -> List[int]:
    """Deterministic greedy ordering with soft backbone diversity decay and cost penalty."""
    n = len(agent_names)
    if n == 0:
        return []
    base = []
    bbs = []
    for i in range(n):
        p = max(0.0, float(probs[i]))
        if bb_costs_norm is not None and cost_beta > 0.0:
            p = p * math.exp(-float(cost_beta) * float(bb_costs_norm[i]))
        base.append(p)
        bbs.append(parse_bb_role(agent_names[i])[0])

    if diversity_alpha <= 0.0:
        return sorted(range(n), key=lambda i: (-base[i], i))

    selected: List[int] = []
    rem = set(range(n))
    counts: Dict[str, int] = defaultdict(int)
    decay = 1.0 + float(diversity_alpha)
    for _ in range(n):
        best_i = min(rem, key=lambda i: (-(base[i] / (decay ** counts[bbs[i]])), i))
        selected.append(best_i)
        rem.remove(best_i)
        counts[bbs[best_i]] += 1
    return selected


def select_agents_adaptive_top_p(
    agent_names: Sequence[str],
    probs: Sequence[float],
    top_p: float,
    k_min: int = 1,
    k_max: int = 12,
    diversity_alpha: float = 0.45,
    bb_costs_norm: Optional[Sequence[float]] = None,
    cost_beta: float = 0.0,
) -> List[int]:
    order = order_agents_cost_diverse(
        agent_names, probs, bb_costs_norm=bb_costs_norm,
        diversity_alpha=diversity_alpha, cost_beta=cost_beta,
    )
    if not order:
        return []
    n = len(order)
    lo = max(1, min(int(k_min), n))
    hi = max(lo, min(int(k_max), n))
    mass = sum(max(0.0, float(probs[i])) for i in order) or 1.0
    chosen: List[int] = []
    cum = 0.0
    for idx in order:
        chosen.append(idx)
        cum += max(0.0, float(probs[idx])) / mass
        if len(chosen) >= lo and (cum >= float(top_p) or len(chosen) >= hi):
            break
    return chosen


def select_agents_entropy_gated(
    agent_names: Sequence[str],
    probs: Sequence[float],
    k_min: int = 1,
    k_max: int = 10,
    entropy_gamma: float = 1.0,
    diversity_alpha: float = 0.45,
    bb_costs_norm: Optional[Sequence[float]] = None,
    cost_beta: float = 0.0,
) -> Tuple[List[int], float]:
    order = order_agents_cost_diverse(
        agent_names, probs, bb_costs_norm=bb_costs_norm,
        diversity_alpha=diversity_alpha, cost_beta=cost_beta,
    )
    if not order:
        return [], 0.0
    n = len(order)
    lo = max(1, min(int(k_min), n))
    hi = max(lo, min(int(k_max), n))
    if n <= 1:
        return order[:lo], 0.0
    raw = [max(0.0, float(probs[i])) for i in order]
    s = sum(raw)
    if s <= 1e-12:
        h_norm = 1.0
    else:
        ent = 0.0
        for p in raw:
            pn = p / s
            if pn > 1e-12:
                ent -= pn * math.log(pn)
        h_norm = max(0.0, min(1.0, ent / math.log(n)))
    k_sel = max(lo, min(hi, int(round(lo + (hi - lo) * (h_norm ** float(entropy_gamma))))))
    return order[:k_sel], round(h_norm, 4)


def select_agents_cascade_early_exit(
    agent_names: Sequence[str],
    probs: Sequence[float],
    answers_map: Dict[str, str],
    k_init: int = 2,
    k_max: int = 8,
    agree_thresh: float = 0.85,
    min_valid: int = 2,
    diversity_alpha: float = 0.45,
    bb_costs_norm: Optional[Sequence[float]] = None,
    cost_beta: float = 0.0,
) -> Tuple[List[int], Dict[str, Any]]:
    """
    Early-Exit Agreement Cascade: reveals `k_init` agents first, then 1 more at a time
    up to `k_max`, exiting early when weighted token-F1 agreement >= `agree_thresh`.
    """
    order = order_agents_cost_diverse(
        agent_names, probs, bb_costs_norm=bb_costs_norm,
        diversity_alpha=diversity_alpha, cost_beta=cost_beta,
    )
    if not order:
        return [], {"exited_early": False, "agree_ratio": 0.0, "k_used": 0}

    n = len(order)
    k0 = max(1, min(int(k_init), n))
    hi = max(k0, min(int(k_max), n))

    def _agree(indices: Sequence[int]) -> Tuple[int, float]:
        items: List[Tuple[str, float]] = []
        buckets: Dict[str, float] = defaultdict(float)
        for idx in indices:
            ag = agent_names[idx]
            ans = str(answers_map.get(ag, "") or "")
            if not ans.strip():
                continue
            key = canon_for_match(ans)
            if key in INVALID_ANSWERS:
                continue
            w = max(1e-6, float(probs[idx]))
            items.append((key, w))
            buckets[key] += w
        if len(items) < int(min_valid) or not buckets:
            return len(items), 0.0
        c_star = max(buckets.items(), key=lambda x: x[1])[0]
        tot_w = sum(w for _, w in items)
        sim_w = sum(w * (1.0 if ck == c_star else f1_score(ck, c_star)) for ck, w in items)
        return len(items), sim_w / max(tot_w, 1e-12)

    chosen = list(order[:k0])
    exited_early = False
    agree_ratio = 0.0
    for next_pos in range(k0, hi + 1):
        n_val, agree_ratio = _agree(chosen)
        if n_val >= int(min_valid) and agree_ratio >= float(agree_thresh):
            exited_early = len(chosen) < hi
            break
        if next_pos < hi:
            chosen.append(order[next_pos])

    return chosen, {
        "exited_early": exited_early,
        "agree_ratio": round(agree_ratio, 4),
        "k_used": len(chosen),
    }


def aggregate_answers(
    agent_answers: Dict[str, str],
    probs: Dict[str, float],
    mode: str = "exact",
    len_penalty: float = 0.02,
    exact_bonus: float = 0.12,
) -> str:
    """Weighted exact voting or pure-Python Expected-F1 MBR consensus."""
    buckets: Dict[str, float] = defaultdict(float)
    raw_map: Dict[str, List[str]] = defaultdict(list)
    for ag, ans in agent_answers.items():
        if not isinstance(ans, str) or not ans.strip():
            continue
        key = canon_for_match(ans)
        if key in INVALID_ANSWERS:
            continue
        buckets[key] += max(0.0, float(probs.get(ag, 0.0)))
        raw_map[key].append(ans)

    if not buckets:
        return ""
    keys = list(buckets.keys())
    if mode != "mbr_f1" or len(keys) == 1:
        best_key = max(keys, key=lambda k: (buckets[k], -len(k), k))
        return Counter(raw_map[best_key]).most_common(1)[0][0]

    tot = sum(buckets.values())
    weights = {k: (buckets[k] / tot if tot > 1e-12 else 1.0 / len(keys)) for k in keys}
    wlens = {k: max(1, len(k.split())) for k in keys}
    avg_wl = sum(weights[k] * wlens[k] for k in keys)

    best_key = keys[0]
    best_score = -1e18
    for ki in keys:
        score = 0.0
        for kj in keys:
            sim = 1.0 if ki == kj else f1_score(ki, kj)
            if ki == kj:
                sim += exact_bonus
            score += weights[kj] * sim
        score -= float(len_penalty) * max(0.0, float(wlens[ki]) - avg_wl)
        if (score > best_score + 1e-12) or (
            abs(score - best_score) <= 1e-12 and weights[ki] > weights[best_key] + 1e-12
        ):
            best_score = score
            best_key = ki
    return Counter(raw_map[best_key]).most_common(1)[0][0]


def select_and_freeze_on_val(
    val_eval_rows: Sequence[Dict[str, Any]],
    baseline_val_f1: float,
    val_tolerance_drop: float = 1.0,
    max_fallback_calls: float = 6.0,
) -> Dict[str, Any]:
    """
    Strictly validation-only selector and freezer:
      1. Filter candidates whose validation F1 >= baseline_val_f1 - val_tolerance_drop.
      2. Among feasible candidates, pick minimum `val_avg_sec` (tie-break: `val_avg_calls`, then `-val_f1_pct`).
      3. If no candidate meets the tolerance, fall back to highest `val_f1_pct` among configs
         with `val_avg_calls <= max_fallback_calls` (or overall highest F1 if none fit).
    Raises ValueError if `val_eval_rows` is empty or contains any test-split marker.
    """
    if not val_eval_rows:
        raise ValueError("val_eval_rows cannot be empty.")

    for row in val_eval_rows:
        if "test_f1_pct" in row or "test_f1" in row or row.get("split") == "test":
            raise ValueError("Leakage guard triggered: test metrics passed to select_and_freeze_on_val!")

    threshold = float(baseline_val_f1) - float(val_tolerance_drop)
    feasible = [r for r in val_eval_rows if float(r["val_f1_pct"]) >= threshold - 1e-9]

    if feasible:
        chosen = min(
            feasible,
            key=lambda r: (float(r["val_avg_sec"]), float(r["val_avg_calls"]), -float(r["val_f1_pct"])),
        )
        rule = f"min_val_sec_subject_to_val_f1>=baseline-{val_tolerance_drop:.1f}"
    else:
        budget_ok = [r for r in val_eval_rows if float(r["val_avg_calls"]) <= float(max_fallback_calls)]
        pool = budget_ok if budget_ok else list(val_eval_rows)
        chosen = max(
            pool,
            key=lambda r: (float(r["val_f1_pct"]), -float(r["val_avg_sec"]), -float(r["val_avg_calls"])),
        )
        rule = f"fallback_max_val_f1_with_calls<={max_fallback_calls:.1f}"

    return {
        "selection_split": "validation",
        "frozen": True,
        "selection_rule": rule,
        "baseline_val_f1_pct": round(float(baseline_val_f1), 4),
        "val_tolerance_drop_pct": float(val_tolerance_drop),
        "n_candidates_evaluated": len(val_eval_rows),
        "n_feasible_candidates": len(feasible),
        "chosen": dict(chosen),
    }
