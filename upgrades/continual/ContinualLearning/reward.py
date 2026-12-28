# -*- coding: utf-8 -*-
"""
ContinualLearning — Phase 3B: Online Reward Regimes (Oracle vs Consensus-Calibrated Label-Free).

Fixes the legacy bugs in `kg_grounding_score`:
  - Legacy code omitted Vietnamese "đúng"/"không" (breaking ViMQA boolean QA).
  - Legacy code hard-scored yes/no at 0.80 (rewarding wrong boolean flips!).
  - Legacy code scored any distractor entity match at 0.90 (rewarding wrong entity picks!).

New Consensus-Calibrated Proxy Reward:
  1. Separates EN/VI yes/no normalization (`yes`/`no`/`đúng`/`có`/`phải`/`không`/`sai`).
  2. When >= 2 agent answers are available (peer consensus / ε-Audit), computes
     Weighted MBR Expected-F1 against the pool of answers, calibrated by validity
     and light span grounding (never blindly giving 0.90 to a distractor entity).
  3. Optionally blends calibrated scorer confidence margin (`s_top1 - s_top2`) when
     an Answer Scorer is available.
  4. Single-agent fallback stays conservative in [0.0, 0.55] so an unverified agent
     never receives inflated 0.80/0.90 confidence that locks out exploration.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

ROOT_DIR = Path(__file__).resolve().parents[3]
_tu_spec = importlib.util.spec_from_file_location(
    "agentrouter_text_utils", ROOT_DIR / "improved" / "agentrouter_train" / "text_utils.py"
)
_tu_mod = importlib.util.module_from_spec(_tu_spec)
_tu_spec.loader.exec_module(_tu_mod)
canon_for_match = _tu_mod.canon_for_match
exact_match = _tu_mod.exact_match
f1_score = _tu_mod.f1_score

# NOTE: Never put Vietnamese "không" (= "no") in _INVALID_ANSWERS!
_INVALID_ANSWERS = {
    "",
    "unknown",
    "none",
    "null",
    "na",
    "n a",
    "not provided",
    "not mentioned",
    "no answer",
    "unanswerable",
    "cannot be determined",
    "invalidplaceholder",
    "không có câu trả lời",
    "không xác định",
    "không thể trả lời",
    "không rõ",
}

_BOOL_YES = {"yes", "true", "đúng", "có", "phải", "đúng vậy", "đúng rồi", "chính xác", "vâng"}
_BOOL_NO = {"no", "false", "không", "sai", "không phải", "không đúng", "chưa"}


def is_valid_answer(ans: str) -> bool:
    c = canon_for_match(ans)
    if not c or c in _INVALID_ANSWERS:
        return False
    if len(c.split()) > 25:
        return False
    return True


def normalize_bool_answer(ans: str, is_yesno: bool = False) -> str:
    """Normalize EN/VI yes/no strings into canonical tokens for consensus agreement."""
    c = canon_for_match(ans)
    if not c:
        return c
    if c in _BOOL_YES or (is_yesno and c.startswith(("đúng ", "có "))):
        return "__bool_yes__"
    if c in _BOOL_NO or (is_yesno and c.startswith(("không ", "sai "))):
        return "__bool_no__"
    return c


def is_boolean_answer(ans: str) -> bool:
    c = canon_for_match(ans)
    return c in _BOOL_YES or c in _BOOL_NO


def _pair_sim(a: str, b: str, is_yesno: bool = False) -> float:
    na = normalize_bool_answer(a, is_yesno=is_yesno)
    nb = normalize_bool_answer(b, is_yesno=is_yesno)
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0
    if na in ("__bool_yes__", "__bool_no__") or nb in ("__bool_yes__", "__bool_no__"):
        return 0.0
    return f1_score(a, b)


def context_span_score(
    answer: str,
    context: str = "",
    is_yesno: bool = False,
) -> float:
    """
    Conservative validity/grounding prior in [0, 0.55] WITHOUT inflating distractors or yes/no:
      - 0.00 : empty / invalid / refusal / overly verbose hallucination
      - 0.45 : valid boolean answer on a yes/no question (needs peer consensus to exceed 0.45!)
      - 0.30 : valid boolean answer on a non-yes/no question (suspicious)
      - 0.52 : exact span present in retrieved context text
      - 0.38 : partial context token overlap (>= 0.5)
      - 0.12 : ungrounded (potential hallucination)
    """
    if not is_valid_answer(answer):
        return 0.0

    c_ans = canon_for_match(answer)
    if c_ans in _BOOL_YES or c_ans in _BOOL_NO:
        return 0.45 if is_yesno else 0.30

    if context:
        c_ctx = canon_for_match(context)
        if c_ans in c_ctx:
            return 0.52
        a_toks = set(c_ans.split())
        ctx_toks = set(c_ctx.split())
        if a_toks and (len(a_toks & ctx_toks) / len(a_toks)) >= 0.5:
            return 0.38
        return 0.12

    return 0.35


def kg_grounding_score(
    answer: str,
    entity_names: Iterable[str],
    context: str = "",
    is_yesno: bool = False,
) -> float:
    """
    Backwards-compatible conservative grounding prior (replaced legacy 0.80/0.90 hard-coding).
    Entity list is intentionally NOT given a blind 0.90 bonus because distractor entities
    in multi-hop contexts are wrong answers most of the time.
    """
    _ = entity_names  # kept for signature compatibility; distractor entities are not trusted blindly
    return context_span_score(answer, context=context, is_yesno=is_yesno)


def mbr_consensus_scores(
    answers_by_agent: Dict[str, str],
    agent_weights: Optional[Dict[str, float]] = None,
    is_yesno: bool = False,
    leave_one_out: bool = True,
) -> Dict[str, float]:
    """
    Compute Minimum-Bayes-Risk (expected F1) consensus reward in [0, 1] for each agent
    against peer answers. `leave_one_out=True` avoids self-agreement inflation.
    """
    agents = list(answers_by_agent.keys())
    if not agents:
        return {}
    if agent_weights is None:
        weights = {a: 1.0 for a in agents}
    else:
        weights = {a: max(0.0, float(agent_weights.get(a, 0.0))) for a in agents}

    out: Dict[str, float] = {}
    for aid in agents:
        ans_a = answers_by_agent.get(aid, "")
        if not is_valid_answer(ans_a):
            out[aid] = 0.0
            continue
        peers = [p for p in agents if (p != aid if leave_one_out else True)]
        if not peers:
            out[aid] = 0.0
            continue
        w_sum = 0.0
        s_sum = 0.0
        for p in peers:
            ans_p = answers_by_agent.get(p, "")
            if not is_valid_answer(ans_p):
                continue
            w = weights.get(p, 1.0)
            if w <= 0.0:
                continue
            w_sum += w
            s_sum += w * _pair_sim(ans_a, ans_p, is_yesno=is_yesno)
        out[aid] = (s_sum / w_sum) if w_sum > 1e-12 else 0.0
    return out


def compute_label_free_rewards(
    selected_agents: Sequence[str],
    answers_by_agent: Dict[str, str],
    entity_names: Iterable[str],
    context: str = "",
    grounding_weight: float = 0.25,
    is_yesno: bool = False,
    scorer_scores: Optional[Dict[str, float]] = None,
    scorer_margin: Optional[float] = None,
    agent_weights: Optional[Dict[str, float]] = None,
) -> Dict[str, float]:
    """
    Consensus-Calibrated Proxy Reward r_t in [0, 1] without gold labels:
      - Single-agent (no peers): uses conservative `context_span_score` (capped <= 0.52),
        optionally modulated by `scorer_scores` / `scorer_margin` when provided.
      - Multi-agent (>=2 agents or peer pool): combines Leave-One-Out MBR F1 consensus
        (weight `1 - grounding_weight`, default 0.75) with conservative span prior
        (`grounding_weight`, default 0.25). Invalid/empty answers always receive 0.0.
    """
    _ = entity_names
    priors = {
        aid: context_span_score(answers_by_agent.get(aid, ""), context=context, is_yesno=is_yesno)
        for aid in selected_agents
    }

    # Build peer pool across all supplied answers_by_agent (supports ε-Audit peer pools)
    peer_pool = {a: answers_by_agent.get(a, "") for a in selected_agents}
    for a, txt in answers_by_agent.items():
        if a not in peer_pool and is_valid_answer(txt):
            peer_pool[a] = txt

    if len(peer_pool) <= 1:
        rewards: Dict[str, float] = {}
        for aid in selected_agents:
            base = priors[aid]
            if base <= 0.0:
                rewards[aid] = 0.0
                continue
            if scorer_scores and aid in scorer_scores:
                sc = max(0.0, min(1.0, float(scorer_scores[aid])))
                base = 0.4 * base + 0.6 * sc
            elif scorer_margin is not None:
                m = max(-1.0, min(1.0, float(scorer_margin)))
                base = max(0.05, min(0.80, base + 0.25 * m))
            rewards[aid] = max(0.0, min(1.0, base))
        return rewards

    mbr = mbr_consensus_scores(peer_pool, agent_weights=agent_weights, is_yesno=is_yesno, leave_one_out=True)
    rewards = {}
    gw = max(0.0, min(0.6, float(grounding_weight)))
    for aid in selected_agents:
        g = priors[aid]
        if g <= 0.0:
            rewards[aid] = 0.0
            continue
        cons = mbr.get(aid, 0.0)
        # If scorer probabilities/scores exist, blend them mildly with MBR consensus
        if scorer_scores and aid in scorer_scores:
            sc = max(0.0, min(1.0, float(scorer_scores[aid])))
            r = 0.55 * cons + 0.25 * sc + 0.20 * min(1.0, g / 0.52)
        else:
            r = (1.0 - gw) * cons + gw * min(1.0, g / 0.52)
        # Guardrail: ungrounded non-boolean hallucinations cannot earn > 0.55 via echo alone
        if not is_yesno and g <= 0.15:
            r = min(r, 0.55)
        rewards[aid] = max(0.0, min(1.0, r))
    return rewards
