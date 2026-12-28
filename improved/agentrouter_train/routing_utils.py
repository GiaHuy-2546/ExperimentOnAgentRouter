# -*- coding: utf-8 -*-
"""
Phase 2 Routing, Selection & Answer Aggregation Utilities:
  - Filtered Hybrid MBR Consensus (token-F1 + optional semantic cosine + excess-length control)
  - Diversity-Aware Top-K Selection (prevents single-backbone collapse)
  - Adaptive Top-p / Entropy-Gated Selection + Real Measured Latency Cost Accounting
"""
import math
import re
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .text_utils import canon_for_match, f1_score

# NOTE: Never include Vietnamese "không" (= "no" in VIMQA yes/no) as invalid!
INVALID_VOTE_ANSWERS = {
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

# Real measured per-backbone inference time (minutes on NewsQA Phase 2, Kaggle T4x2)
DEFAULT_BACKBONE_LATENCY_MIN: Dict[str, float] = {
    "qwen2p5_3b": 6.6,
    "llama3p2_3b": 7.9,
    "phi3p5_mini": 16.4,
    "gemma2_2b": 47.8,
}

# Large-4 squad (+ Qwen3.5-9B optional). Values are rough proxy seconds/call on L4 24GB
# UNTIL overwritten by real measurements from `telemetry_large4.json` (Step 1).
LARGE4_BACKBONES = ("qwen2p5_7b", "llama3_8b", "mixtral_8x7b", "gpt_oss_20b")
DEFAULT_LARGE4_LATENCY_SEC: Dict[str, float] = {
    "qwen2p5_7b": 1.0,
    "llama3_8b": 1.1,
    "mixtral_8x7b": 3.5,
    "gpt_oss_20b": 2.2,
    "qwen3p5_9b": 1.3,
}


def load_backbone_latencies(
    telemetry_path: Optional[str] = None,
    lang: Optional[str] = None,
    prompt: Optional[str] = None,
    include_small: bool = True,
) -> Tuple[Dict[str, float], bool]:
    """
    Load per-backbone latency (seconds/call) from `telemetry_large4.json` if provided.
    Falls back to proxy defaults (`is_measured=False`) when the telemetry file is absent.
    Supports both flat `{llm: sec}` and nested `{models: {llm: {by_lang, by_prompt, by_lang_prompt, mean_sec}}}`.
    """
    import json
    import os

    costs: Dict[str, float] = {}
    if include_small:
        for k, v_min in DEFAULT_BACKBONE_LATENCY_MIN.items():
            costs[k] = float(v_min)
    costs.update({k: float(v) for k, v in DEFAULT_LARGE4_LATENCY_SEC.items()})
    is_measured = False

    if telemetry_path and os.path.exists(telemetry_path):
        with open(telemetry_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        models = data.get("models", data) if isinstance(data, dict) else {}
        if isinstance(models, dict):
            for llm_key, entry in models.items():
                k = str(llm_key).strip().lower()
                if isinstance(entry, (int, float)):
                    costs[k] = float(entry)
                    is_measured = True
                    continue
                if not isinstance(entry, dict):
                    continue
                val = None
                if lang and prompt:
                    val = entry.get("by_lang_prompt", {}).get(f"{lang}:{prompt}")
                if val is None and lang:
                    v_l = entry.get("by_lang", {}).get(lang)
                    val = v_l.get("latency_sec") if isinstance(v_l, dict) else v_l
                if val is None and prompt:
                    v_p = entry.get("by_prompt", {}).get(prompt)
                    val = v_p.get("latency_sec") if isinstance(v_p, dict) else v_p
                if val is None:
                    val = entry.get("mean_latency_sec", entry.get("latency_sec", entry.get("sec_per_call")))
                if isinstance(val, (int, float)) and val > 0:
                    costs[k] = float(val)
                    is_measured = True
    return costs, is_measured


def parse_backbone_role(agent_id: str) -> Tuple[str, str]:
    m = re.match(r"^BACKBONE::(.+?)::AGENT::(.+)$", str(agent_id or ""), flags=re.I)
    if m:
        return m.group(1).strip().lower(), m.group(2).strip().lower()
    return "unknown", str(agent_id or "").strip().lower()


def parse_backbone_costs(cost_spec: str = "") -> Dict[str, float]:
    """
    Parse cost map like 'qwen2p5_3b:6.6,llama3p2_3b:7.9,phi3p5_mini:16.4,gemma2_2b:47.8'.
    Returns normalized costs (mean=1.0 across known backbones) AND raw latencies.
    """
    raw = dict(DEFAULT_BACKBONE_LATENCY_MIN)
    if cost_spec and cost_spec.strip():
        for part in cost_spec.split(","):
            if ":" in part:
                k, v = part.split(":", 1)
                try:
                    raw[k.strip().lower()] = float(v.strip())
                except Exception:
                    pass
    return raw


def normalized_agent_cost_vector(agent_names: Sequence[str], raw_bb_costs: Optional[Dict[str, float]] = None) -> List[float]:
    """Return per-agent latency cost normalized so max cost = 1.0 (for stable loss scaling)."""
    costs = raw_bb_costs or DEFAULT_BACKBONE_LATENCY_MIN
    vals = []
    for ag in agent_names:
        bb, _ = parse_backbone_role(ag)
        vals.append(float(costs.get(bb, 10.0)))
    mx = max(vals) if vals else 1.0
    return [v / max(mx, 1e-9) for v in vals]


def query_latency_fraction(selected_agents: Sequence[str], all_agents: Sequence[str], raw_bb_costs: Optional[Dict[str, float]] = None) -> float:
    """
    Compute fraction of full-24-agent wall-clock latency incurred by running `selected_agents`.
    Each agent of backbone `bb` costs `raw_bb_costs[bb] / 6` (proportional to Session 1 measured time).
    """
    costs = raw_bb_costs or DEFAULT_BACKBONE_LATENCY_MIN
    total = sum(float(costs.get(parse_backbone_role(ag)[0], 10.0)) for ag in all_agents)
    used = sum(float(costs.get(parse_backbone_role(ag)[0], 10.0)) for ag in selected_agents)
    return used / max(total, 1e-9)


def aggregate_answers_exact(agent_answers: Dict[str, str], probs: Dict[str, float]) -> str:
    """Baseline exact-string weighted voting (invalid placeholders excluded)."""
    buckets: Dict[str, float] = defaultdict(float)
    raw_map: Dict[str, List[str]] = defaultdict(list)
    for ag, ans in agent_answers.items():
        if not isinstance(ans, str) or not ans.strip():
            continue
        key = canon_for_match(ans)
        if key in INVALID_VOTE_ANSWERS:
            continue
        buckets[key] += float(probs.get(ag, 0.0))
        raw_map[key].append(ans)

    if not buckets:
        return ""
    best_key = max(buckets.items(), key=lambda x: x[1])[0]
    return Counter(raw_map[best_key]).most_common(1)[0][0]


def aggregate_answers_mbr(
    agent_answers: Dict[str, str],
    probs: Dict[str, float],
    sem_vecs: Optional[Dict[str, np.ndarray]] = None,
    beta_sem: float = 0.0,
    exact_bonus: float = 0.12,
    len_penalty: float = 0.02,
) -> str:
    """
    Filtered Hybrid Minimum Bayes Risk (MBR) Weighted Consensus:
      score(c_i) = sum_j W_j * [(1 - beta) * F1(c_i, c_j) + beta * cos(e_i, e_j) + exact_bonus * I(i==j)]
                   - len_penalty * max(0, word_len(c_i) - weighted_avg_word_len)
    - Uses excess-length penalty (relative to weighted mean length) so verbose noisy outliers
      cannot hijack token-F1 overlap without hurting genuinely long valid answers.
    - When `sem_vecs` is None or `beta_sem <= 0`, runs pure Expected-F1 MBR (zero extra compute).
    """
    buckets: Dict[str, float] = defaultdict(float)
    raw_map: Dict[str, List[str]] = defaultdict(list)
    for ag, ans in agent_answers.items():
        if not isinstance(ans, str) or not ans.strip():
            continue
        key = canon_for_match(ans)
        if key in INVALID_VOTE_ANSWERS:
            continue
        w = max(0.0, float(probs.get(ag, 0.0)))
        buckets[key] += w
        raw_map[key].append(ans)

    if not buckets:
        return ""

    keys = list(buckets.keys())
    if len(keys) == 1:
        return Counter(raw_map[keys[0]]).most_common(1)[0][0]

    total_w = sum(buckets.values())
    if total_w <= 1e-12:
        weights = {k: 1.0 / len(keys) for k in keys}
    else:
        weights = {k: buckets[k] / total_w for k in keys}

    reps = {k: Counter(raw_map[k]).most_common(1)[0][0] for k in keys}
    word_lens = {k: max(1, len(k.split())) for k in keys}
    avg_wlen = sum(weights[k] * word_lens[k] for k in keys)

    use_sem = (sem_vecs is not None) and (beta_sem > 0.0)
    beta = float(beta_sem) if use_sem else 0.0

    best_key = keys[0]
    best_score = -1e18
    for ki in keys:
        vi = sem_vecs.get(ki) if use_sem else None
        score = 0.0
        for kj in keys:
            wj = weights[kj]
            tok_sim = 1.0 if ki == kj else f1_score(ki, kj)
            if use_sem and (vi is not None) and (kj in sem_vecs):
                cos_sim = float(np.dot(vi, sem_vecs[kj]))
                cos_sim = max(0.0, min(1.0, cos_sim))
                sim = (1.0 - beta) * tok_sim + beta * cos_sim
            else:
                sim = tok_sim
            if ki == kj:
                sim += exact_bonus
            score += wj * sim

        # Excess-length penalty prevents verbose outliers from winning by partial overlap
        excess = max(0.0, float(word_lens[ki]) - avg_wlen)
        score -= float(len_penalty) * excess

        # Deterministic tie-break: higher bucket mass, then shorter length, then lexicographic
        if (score > best_score + 1e-12) or (
            abs(score - best_score) <= 1e-12
            and (weights[ki] > weights[best_key] + 1e-12)
        ):
            best_score = score
            best_key = ki

    return reps[best_key]


def select_agents_diverse_order(
    agent_names: Sequence[str],
    probs: Sequence[float],
    diversity_alpha: float = 0.0,
    cost_penalties: Optional[Sequence[float]] = None,
    cost_beta: float = 0.0,
) -> List[int]:
    """
    Order all agent indices greedily with soft cross-backbone diversity decay:
      effective_score_t(i) = (probs[i] * exp(-cost_beta * cost[i])) / (1 + diversity_alpha) ** count[bb(i)]
    When diversity_alpha == 0 and cost_beta == 0, matches Baseline deterministic sort by (-prob, idx).
    """
    A = len(agent_names)
    base_scores = []
    bbs = []
    for i in range(A):
        p = float(probs[i])
        if cost_penalties is not None and cost_beta > 0.0:
            p = p * math.exp(-float(cost_beta) * float(cost_penalties[i]))
        base_scores.append(p)
        bbs.append(parse_backbone_role(agent_names[i])[0])

    if diversity_alpha <= 0.0:
        return sorted(range(A), key=lambda i: (-base_scores[i], i))

    selected: List[int] = []
    remaining = set(range(A))
    bb_counts: Dict[str, int] = defaultdict(int)
    decay_base = 1.0 + float(diversity_alpha)

    for _ in range(A):
        best_i = min(
            remaining,
            key=lambda i: (-(base_scores[i] / (decay_base ** bb_counts[bbs[i]])), i),
        )
        selected.append(best_i)
        remaining.remove(best_i)
        bb_counts[bbs[best_i]] += 1
    return selected


def select_agents_adaptive_top_p(
    agent_names: Sequence[str],
    probs: Sequence[float],
    top_p: float = 0.6,
    k_min: int = 1,
    k_max: int = 12,
    diversity_alpha: float = 0.0,
    cost_penalties: Optional[Sequence[float]] = None,
    cost_beta: float = 0.0,
) -> List[int]:
    """
    Select smallest prefix (clamped to [k_min, k_max]) from the diversity/cost-aware ranking
    whose cumulative original router probability >= top_p.
    """
    A = len(agent_names)
    k_lo = max(1, min(int(k_min), A))
    k_hi = max(k_lo, min(int(k_max), A))
    order = select_agents_diverse_order(
        agent_names, probs, diversity_alpha=diversity_alpha,
        cost_penalties=cost_penalties, cost_beta=cost_beta,
    )
    chosen: List[int] = []
    cum = 0.0
    for idx in order:
        chosen.append(idx)
        cum += float(probs[idx])
        if len(chosen) >= k_lo and (cum >= float(top_p) or len(chosen) >= k_hi):
            break
    return chosen
