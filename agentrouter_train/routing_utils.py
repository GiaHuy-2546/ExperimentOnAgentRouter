# -*- coding: utf-8 -*-
"""
Phase 2 & Resource-Efficiency Routing, Selection & Answer Aggregation Utilities:
  - Filtered Hybrid MBR Consensus (token-F1 + optional semantic cosine + excess-length control)
  - Diversity-Aware Top-K Selection (prevents single-backbone collapse)
  - Adaptive Top-p, Entropy-Gated, and Early-Exit Agreement Cascade Selection
  - 2D (backbone x strategy) Real Measured Latency, Token, and VRAM Resource Accounting
  - Pool Masking & Validation-Guided Cost-Utility Pool Pruning
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    import numpy as np
except ImportError:  # Allow pure-Python tests/utilities without numpy installed
    np = None  # type: ignore[assignment]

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

# Real measured per-agent-call latency (seconds/call on NewsQA Phase 2, Kaggle T4x2)
DEFAULT_AGENT_CALL_SEC: Dict[str, float] = {
    "qwen2p5_3b": 0.095,
    "llama3p2_3b": 0.114,
    "phi3p5_mini": 0.280,
    "gemma2_2b": 0.903,
}

# Strategy-level compute / token overhead multipliers (relative to raw single-pass prompt)
DEFAULT_STRATEGY_COST_MULT: Dict[str, float] = {
    "raw": 1.00,
    "summary": 1.05,
    "sc": 1.15,
    "cot": 1.20,
    "react_reflect": 1.25,
    "mad": 1.30,
}

# Real measured Phase 1b KG construction latency (seconds/query on Kaggle T4x2)
DEFAULT_GRAPH_LLM24_SEC: Dict[str, float] = {
    "hotpotqa": 4.283,
    "newsqa": 2.330,
    "default": 3.30,
}
DEFAULT_GRAPH_ZEROLLM_SEC: float = 0.04

# Approximate FP16 VRAM footprint (GB) per unique active backbone loaded on GPU
DEFAULT_BACKBONE_VRAM_GB: Dict[str, float] = {
    "qwen2p5_3b": 6.5,
    "llama3p2_3b": 6.8,
    "phi3p5_mini": 8.0,
    "gemma2_2b": 6.0,
}


def parse_backbone_role(agent_id: str) -> Tuple[str, str]:
    m = re.match(r"^BACKBONE::(.+?)::AGENT::(.+)$", str(agent_id or ""), flags=re.I)
    if m:
        return m.group(1).strip().lower(), m.group(2).strip().lower()
    return "unknown", str(agent_id or "").strip().lower()


def _norm_token(s: str) -> str:
    s = (s or "").strip().lower()
    return re.sub(r"[\s\-]+", "_", s)


def parse_backbone_costs(cost_spec: str = "") -> Dict[str, float]:
    """
    Parse cost map like 'qwen2p5_3b:6.6,llama3p2_3b:7.9,phi3p5_mini:16.4,gemma2_2b:47.8'.
    """
    raw = dict(DEFAULT_BACKBONE_LATENCY_MIN)
    if cost_spec and cost_spec.strip():
        for part in cost_spec.split(","):
            if ":" in part:
                k, v = part.split(":", 1)
                try:
                    raw[_norm_token(k)] = float(v.strip())
                except Exception:
                    pass
    return raw


def parse_strategy_costs(spec: str = "") -> Dict[str, float]:
    """
    Parse strategy multiplier map like 'raw:1.0,cot:1.2,sc:1.15,mad:1.3,react_reflect:1.25,summary:1.05'.
    """
    mults = dict(DEFAULT_STRATEGY_COST_MULT)
    if spec and spec.strip():
        for part in spec.split(","):
            if ":" in part:
                k, v = part.split(":", 1)
                try:
                    mults[_norm_token(k)] = float(v.strip())
                except Exception:
                    pass
    return mults


def agent_call_latency_sec(
    agent_id: str,
    raw_bb_costs: Optional[Dict[str, float]] = None,
    strategy_mults: Optional[Dict[str, float]] = None,
    use_strategy_mult: bool = False,
) -> float:
    """
    Estimated single-call latency (seconds) for an agent, anchored to measured Kaggle T4x2 timings.
    Scales `DEFAULT_AGENT_CALL_SEC[bb]` by `(raw_bb_costs[bb] / DEFAULT_BACKBONE_LATENCY_MIN[bb])`
    when custom `raw_bb_costs` are supplied, and optionally multiplies by `strategy_mults[role]`.
    """
    bb, role = parse_backbone_role(agent_id)
    base_sec = float(DEFAULT_AGENT_CALL_SEC.get(bb, 0.25))
    if raw_bb_costs is not None and bb in raw_bb_costs:
        ref_min = float(DEFAULT_BACKBONE_LATENCY_MIN.get(bb, 0.0))
        if ref_min > 1e-9:
            base_sec = base_sec * (float(raw_bb_costs[bb]) / ref_min)
        else:
            # Unknown custom backbone: rough conversion from minutes/700 queries
            base_sec = max(0.01, float(raw_bb_costs[bb]) * 60.0 / 4200.0)
    if use_strategy_mult:
        sm = strategy_mults if strategy_mults is not None else DEFAULT_STRATEGY_COST_MULT
        base_sec *= float(sm.get(role, 1.0))
    return max(1e-6, base_sec)


def normalized_agent_cost_vector(
    agent_names: Sequence[str],
    raw_bb_costs: Optional[Dict[str, float]] = None,
    strategy_mults: Optional[Dict[str, float]] = None,
    use_strategy_mult: bool = False,
) -> List[float]:
    """Return per-agent latency cost normalized so max cost = 1.0 (for stable loss scaling)."""
    if use_strategy_mult:
        vals = [
            agent_call_latency_sec(
                ag,
                raw_bb_costs=raw_bb_costs,
                strategy_mults=strategy_mults,
                use_strategy_mult=True,
            )
            for ag in agent_names
        ]
    else:
        costs = raw_bb_costs or DEFAULT_BACKBONE_LATENCY_MIN
        vals = []
        for ag in agent_names:
            bb, _ = parse_backbone_role(ag)
            vals.append(float(costs.get(bb, 10.0)))
    mx = max(vals) if vals else 1.0
    return [v / max(mx, 1e-9) for v in vals]


def query_latency_fraction(
    selected_agents: Sequence[str],
    all_agents: Sequence[str],
    raw_bb_costs: Optional[Dict[str, float]] = None,
    strategy_mults: Optional[Dict[str, float]] = None,
    use_strategy_mult: bool = False,
) -> float:
    """
    Compute fraction of full-pool wall-clock latency incurred by running `selected_agents`.
    """
    if use_strategy_mult:
        total = sum(
            agent_call_latency_sec(ag, raw_bb_costs, strategy_mults, True)
            for ag in all_agents
        )
        used = sum(
            agent_call_latency_sec(ag, raw_bb_costs, strategy_mults, True)
            for ag in selected_agents
        )
    else:
        costs = raw_bb_costs or DEFAULT_BACKBONE_LATENCY_MIN
        total = sum(float(costs.get(parse_backbone_role(ag)[0], 10.0)) for ag in all_agents)
        used = sum(float(costs.get(parse_backbone_role(ag)[0], 10.0)) for ag in selected_agents)
    return used / max(total, 1e-9)


def query_latency_sec(
    selected_agents: Sequence[str],
    raw_bb_costs: Optional[Dict[str, float]] = None,
    strategy_mults: Optional[Dict[str, float]] = None,
    use_strategy_mult: bool = False,
    graph_build_sec: float = 0.0,
) -> float:
    """Total estimated wall-clock seconds for 1 query (graph build + selected agent calls)."""
    qa_sec = sum(
        agent_call_latency_sec(
            ag,
            raw_bb_costs=raw_bb_costs,
            strategy_mults=strategy_mults,
            use_strategy_mult=use_strategy_mult,
        )
        for ag in selected_agents
    )
    return max(0.0, float(graph_build_sec)) + qa_sec


def estimate_query_tokens(
    selected_agents: Sequence[str],
    answers_map: Dict[str, str],
    graph_llm_calls: int = 0,
    strategy_mults: Optional[Dict[str, float]] = None,
    avg_qa_prompt_tokens: int = 650,
    avg_kg_prompt_tokens: int = 850,
) -> int:
    """
    Estimate total tokens (prompt + completion) consumed for 1 query:
      - Graph-build LLM calls (0 for KG-ZeroLLM, 24 for KG-LLM-24)
      - QA calls: `avg_qa_prompt_tokens * strategy_mult + estimated output tokens`
    Output tokens approximate words * 1.35 (+ JSON wrapper overhead ~12 tokens).
    """
    sm = strategy_mults if strategy_mults is not None else DEFAULT_STRATEGY_COST_MULT
    kg_tokens = max(0, int(graph_llm_calls)) * int(avg_kg_prompt_tokens)
    qa_tokens = 0.0
    for ag in selected_agents:
        _, role = parse_backbone_role(ag)
        mult = float(sm.get(role, 1.0))
        ans = str(answers_map.get(ag, "") or "")
        out_tok = int(math.ceil(len(ans.split()) * 1.35)) + 12
        qa_tokens += float(avg_qa_prompt_tokens) * mult + out_tok
    return int(round(kg_tokens + qa_tokens))


def pool_vram_gb(active_agents: Sequence[str]) -> float:
    """Approximate combined FP16 VRAM footprint (GB) of unique active backbones."""
    unique_bbs = {parse_backbone_role(ag)[0] for ag in active_agents}
    return round(sum(float(DEFAULT_BACKBONE_VRAM_GB.get(bb, 6.5)) for bb in unique_bbs), 2)


def build_active_agent_mask(
    agent_names: Sequence[str],
    exclude_backbones: Sequence[str] = (),
    exclude_roles: Sequence[str] = (),
    allowed_agents: Optional[Sequence[str]] = None,
) -> List[bool]:
    """
    Build boolean mask over `agent_names` for pool pruning.
    Matches backbones, roles, and allowed agent IDs case-insensitively with normalization.
    Raises ValueError if no active agents remain.
    """
    ex_bb = {_norm_token(x) for x in exclude_backbones if str(x).strip()}
    ex_ro = {_norm_token(x) for x in exclude_roles if str(x).strip()}
    allow_set = None
    if allowed_agents is not None:
        allow_set = {str(x).strip().lower() for x in allowed_agents if str(x).strip()}

    mask: List[bool] = []
    for ag in agent_names:
        bb, role = parse_backbone_role(ag)
        bb_n, role_n = _norm_token(bb), _norm_token(role)
        ok = (bb_n not in ex_bb) and (role_n not in ex_ro)
        if ok and allow_set is not None:
            ok = str(ag).strip().lower() in allow_set
        mask.append(ok)

    if not any(mask):
        raise ValueError(
            f"Pool pruning left 0 active agents! exclude_backbones={sorted(ex_bb)}, "
            f"exclude_roles={sorted(ex_ro)}, allowed_count={len(allow_set) if allow_set is not None else 'all'}"
        )
    return mask


def val_guided_cost_utility_prune(
    val_per_q_f1: Sequence[Dict[str, float]],
    agent_names: Sequence[str],
    target_size: int,
    raw_bb_costs: Optional[Dict[str, float]] = None,
    strategy_mults: Optional[Dict[str, float]] = None,
    use_strategy_mult: bool = True,
    cost_exponent: float = 0.5,
) -> Tuple[List[str], List[Dict[str, Any]]]:
    """
    Greedy forward selection on validation per-question F1 maximizing:
        utility(a) = (marginal_oracle_f1_gain + 1e-6 * mean_f1(a)) / (call_latency_sec(a) ** cost_exponent)
    Returns `(selected_agent_ids, selection_trace)`.
    """
    if not agent_names:
        return [], []
    n_q = len(val_per_q_f1)
    t_size = max(1, min(int(target_size), len(agent_names)))

    costs = {
        ag: agent_call_latency_sec(
            ag,
            raw_bb_costs=raw_bb_costs,
            strategy_mults=strategy_mults,
            use_strategy_mult=use_strategy_mult,
        )
        for ag in agent_names
    }
    mean_f1s = {
        ag: (sum(float(q.get(ag, 0.0)) for q in val_per_q_f1) / max(n_q, 1))
        for ag in agent_names
    }

    best_so_far = [0.0] * n_q
    selected: List[str] = []
    remaining = list(agent_names)
    trace: List[Dict[str, Any]] = []

    for step in range(1, t_size + 1):
        best_ag = remaining[0]
        best_score = -1e18
        best_gain = -1.0
        best_oracle = 0.0
        for ag in remaining:
            new_sum = 0.0
            for i, q in enumerate(val_per_q_f1):
                v = float(q.get(ag, 0.0))
                new_sum += v if v > best_so_far[i] else best_so_far[i]
            cur_sum = sum(best_so_far)
            marg_gain = (new_sum - cur_sum) / max(n_q, 1)
            denom = costs[ag] ** float(cost_exponent)
            score = (marg_gain + 1e-6 * mean_f1s[ag]) / max(denom, 1e-9)
            if (score > best_score + 1e-12) or (
                abs(score - best_score) <= 1e-12 and mean_f1s[ag] > mean_f1s[best_ag] + 1e-12
            ):
                best_score = score
                best_ag = ag
                best_gain = marg_gain
                best_oracle = new_sum / max(n_q, 1)

        selected.append(best_ag)
        remaining.remove(best_ag)
        for i, q in enumerate(val_per_q_f1):
            v = float(q.get(best_ag, 0.0))
            if v > best_so_far[i]:
                best_so_far[i] = v

        trace.append({
            "step": step,
            "agent_id": best_ag,
            "marginal_oracle_f1_gain": round(best_gain, 6),
            "val_oracle_f1": round(best_oracle, 6),
            "val_mean_f1": round(mean_f1s[best_ag], 6),
            "call_latency_sec": round(costs[best_ag], 4),
            "utility_score": round(best_score, 6),
            "pool_vram_gb": pool_vram_gb(selected),
        })

    return selected, trace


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
    sem_vecs: Optional[Dict[str, Any]] = None,
    beta_sem: float = 0.0,
    exact_bonus: float = 0.12,
    len_penalty: float = 0.02,
) -> str:
    """
    Filtered Hybrid Minimum Bayes Risk (MBR) Weighted Consensus:
      score(c_i) = sum_j W_j * [(1 - beta) * F1(c_i, c_j) + beta * cos(e_i, e_j) + exact_bonus * I(i==j)]
                   - len_penalty * max(0, word_len(c_i) - weighted_avg_word_len)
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

    use_sem = (np is not None) and (sem_vecs is not None) and (beta_sem > 0.0)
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

        excess = max(0.0, float(word_lens[ki]) - avg_wlen)
        score -= float(len_penalty) * excess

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
    active_mask: Optional[Sequence[bool]] = None,
) -> List[int]:
    """
    Order active agent indices greedily with soft cross-backbone diversity decay:
      effective_score_t(i) = (probs[i] * exp(-cost_beta * cost[i])) / (1 + diversity_alpha) ** count[bb(i)]
    When `active_mask` is provided, only indices with `active_mask[i] == True` are returned.
    """
    A = len(agent_names)
    active_indices = [
        i for i in range(A) if (active_mask is None or bool(active_mask[i]))
    ]
    if not active_indices:
        return []

    base_scores: Dict[int, float] = {}
    bbs: Dict[int, str] = {}
    for i in active_indices:
        p = float(probs[i])
        if cost_penalties is not None and cost_beta > 0.0:
            p = p * math.exp(-float(cost_beta) * float(cost_penalties[i]))
        base_scores[i] = p
        bbs[i] = parse_backbone_role(agent_names[i])[0]

    if diversity_alpha <= 0.0:
        return sorted(active_indices, key=lambda i: (-base_scores[i], i))

    selected: List[int] = []
    remaining = set(active_indices)
    bb_counts: Dict[str, int] = defaultdict(int)
    decay_base = 1.0 + float(diversity_alpha)

    for _ in range(len(active_indices)):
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
    active_mask: Optional[Sequence[bool]] = None,
) -> List[int]:
    """
    Select smallest prefix (clamped to [k_min, k_max]) from the diversity/cost-aware ranking
    whose cumulative active-renormalized router probability >= top_p.
    """
    order = select_agents_diverse_order(
        agent_names,
        probs,
        diversity_alpha=diversity_alpha,
        cost_penalties=cost_penalties,
        cost_beta=cost_beta,
        active_mask=active_mask,
    )
    if not order:
        return []
    n_act = len(order)
    k_lo = max(1, min(int(k_min), n_act))
    k_hi = max(k_lo, min(int(k_max), n_act))

    act_mass = sum(max(0.0, float(probs[i])) for i in order)
    norm_denom = act_mass if act_mass > 1e-12 else 1.0

    chosen: List[int] = []
    cum = 0.0
    for idx in order:
        chosen.append(idx)
        cum += max(0.0, float(probs[idx])) / norm_denom
        if len(chosen) >= k_lo and (cum >= float(top_p) or len(chosen) >= k_hi):
            break
    return chosen


def select_agents_entropy_gated(
    agent_names: Sequence[str],
    probs: Sequence[float],
    k_min: int = 1,
    k_max: int = 10,
    entropy_gamma: float = 1.0,
    diversity_alpha: float = 0.0,
    cost_penalties: Optional[Sequence[float]] = None,
    cost_beta: float = 0.0,
    active_mask: Optional[Sequence[bool]] = None,
) -> Tuple[List[int], float]:
    """
    Select K dynamically from normalized Shannon entropy of router probabilities over active agents:
      H_norm = H(p_active) / log(|active|)  in [0, 1]
      K = clamp(round(k_min + (k_max - k_min) * (H_norm ** entropy_gamma)), k_min, min(k_max, |active|))
    Returns `(selected_indices, H_norm)`.
    """
    order = select_agents_diverse_order(
        agent_names,
        probs,
        diversity_alpha=diversity_alpha,
        cost_penalties=cost_penalties,
        cost_beta=cost_beta,
        active_mask=active_mask,
    )
    if not order:
        return [], 0.0

    n_act = len(order)
    k_lo = max(1, min(int(k_min), n_act))
    k_hi = max(k_lo, min(int(k_max), n_act))

    if n_act <= 1:
        return order[:k_lo], 0.0

    raw_ps = [max(0.0, float(probs[i])) for i in order]
    s = sum(raw_ps)
    if s <= 1e-12:
        h_norm = 1.0
    else:
        ent = 0.0
        for p in raw_ps:
            pn = p / s
            if pn > 1e-12:
                ent -= pn * math.log(pn)
        h_norm = max(0.0, min(1.0, ent / math.log(n_act)))

    k_raw = k_lo + (k_hi - k_lo) * (h_norm ** float(entropy_gamma))
    k_sel = max(k_lo, min(k_hi, int(round(k_raw))))
    return order[:k_sel], round(h_norm, 4)


def select_agents_cascade_early_exit(
    agent_names: Sequence[str],
    probs: Sequence[float],
    answers_map: Dict[str, str],
    k_init: int = 2,
    k_max: int = 10,
    agree_thresh: float = 0.85,
    min_valid: int = 2,
    diversity_alpha: float = 0.0,
    cost_penalties: Optional[Sequence[float]] = None,
    cost_beta: float = 0.0,
    active_mask: Optional[Sequence[bool]] = None,
) -> Tuple[List[int], Dict[str, Any]]:
    """
    Early-Exit Agreement Cascade:
      1. Rank active agents using diversity/cost-aware ordering.
      2. Reveal `k_init` agents first; then reveal 1 additional agent at a time up to `k_max`.
      3. Once at least `min_valid` non-placeholder answers exist, compute weighted token-F1
         agreement against the highest-weight canonical answer `c_star`.
      4. Stop immediately if `agree_ratio >= agree_thresh`.
    Returns `(chosen_indices, {"exited_early": bool, "agree_ratio": float, "k_used": int})`.
    """
    order = select_agents_diverse_order(
        agent_names,
        probs,
        diversity_alpha=diversity_alpha,
        cost_penalties=cost_penalties,
        cost_beta=cost_beta,
        active_mask=active_mask,
    )
    if not order:
        return [], {"exited_early": False, "agree_ratio": 0.0, "k_used": 0}

    n_act = len(order)
    k0 = max(1, min(int(k_init), n_act))
    k_hi = max(k0, min(int(k_max), n_act))

    def _compute_agree(indices: Sequence[int]) -> Tuple[int, float]:
        valid_items: List[Tuple[str, float]] = []
        buckets: Dict[str, float] = defaultdict(float)
        for idx in indices:
            ag = agent_names[idx]
            ans = str(answers_map.get(ag, "") or "")
            if not ans.strip():
                continue
            key = canon_for_match(ans)
            if key in INVALID_VOTE_ANSWERS:
                continue
            w = max(1e-6, float(probs[idx]))
            valid_items.append((key, w))
            buckets[key] += w
        if len(valid_items) < int(min_valid) or not buckets:
            return len(valid_items), 0.0
        c_star = max(buckets.items(), key=lambda x: x[1])[0]
        total_w = sum(w for _, w in valid_items)
        agree_sum = sum(w * (1.0 if ck == c_star else f1_score(ck, c_star)) for ck, w in valid_items)
        return len(valid_items), agree_sum / max(total_w, 1e-12)

    chosen = list(order[:k0])
    exited_early = False
    agree_ratio = 0.0

    for next_pos in range(k0, k_hi + 1):
        n_val, agree_ratio = _compute_agree(chosen)
        if n_val >= int(min_valid) and agree_ratio >= float(agree_thresh):
            exited_early = (len(chosen) < k_hi)
            break
        if next_pos < k_hi:
            chosen.append(order[next_pos])

    return chosen, {
        "exited_early": exited_early,
        "agree_ratio": round(agree_ratio, 4),
        "k_used": len(chosen),
    }
