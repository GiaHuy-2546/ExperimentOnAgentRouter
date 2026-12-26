# -*- coding: utf-8 -*-
"""
ContinualLearning — Phase 3B: Online Reward Regimes (Oracle vs Label-Free).

Supports both regimes defined in Track #3:
  1. Oracle / Delayed User Feedback: exact F1/EM against ground truth.
  2. Label-Free Self-Supervised Feedback: proxy reward r_t in [0, 1] computed WITHOUT
     gold labels using:
       - KG Grounding Confidence: does the agent's answer ground cleanly onto an entity
         or text span in the retrieved KG subgraph?
       - Top-2 Consistency (on high-uncertainty queries): queries top-2 agents (K=2)
         and combines mutual F1 agreement + grounding confidence to reward consistent
         grounded answers and penalize hallucinated/empty responses.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

ROOT_DIR = Path(__file__).resolve().parents[3]
_tu_spec = importlib.util.spec_from_file_location(
    "agentrouter_text_utils", ROOT_DIR / "improved" / "agentrouter_train" / "text_utils.py"
)
_tu_mod = importlib.util.module_from_spec(_tu_spec)
_tu_spec.loader.exec_module(_tu_mod)
canon_for_match = _tu_mod.canon_for_match
exact_match = _tu_mod.exact_match
f1_score = _tu_mod.f1_score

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
    "cannot be determined",
    "invalidplaceholder",
}


def is_valid_answer(ans: str) -> bool:
    c = canon_for_match(ans)
    if not c or c in _INVALID_ANSWERS:
        return False
    if len(c.split()) > 18:
        return False
    return True


def kg_grounding_score(
    answer: str,
    entity_names: Iterable[str],
    context: str = "",
) -> float:
    """
    Compute label-free KG grounding confidence in [0, 1] without gold labels:
      - 0.00 : empty / invalid / refusal / overly verbose hallucination
      - 0.90 : exact canonical match to a KG entity (or yes/no for boolean QA)
      - 0.72 : high token overlap (F1 >= 0.5) with a KG entity
      - 0.55 : exact span present in retrieved context text
      - 0.15 : ungrounded (potential hallucination)
    """
    if not is_valid_answer(answer):
        return 0.0

    c_ans = canon_for_match(answer)
    if c_ans in ("yes", "no"):
        return 0.80

    ent_canon = [canon_for_match(e) for e in entity_names if e]
    ent_set = set(ent_canon)

    if c_ans in ent_set:
        return 0.90

    # Check high token overlap with any entity in the retrieved KG subgraph
    best_ent_f1 = 0.0
    for ec in ent_canon:
        if not ec:
            continue
        if c_ans in ec or ec in c_ans:
            best_ent_f1 = max(best_ent_f1, f1_score(c_ans, ec))
            if best_ent_f1 >= 0.8:
                break
    if best_ent_f1 >= 0.5:
        return 0.72

    if context:
        c_ctx = canon_for_match(context)
        if c_ans in c_ctx:
            return 0.55

    return 0.15


def compute_label_free_rewards(
    selected_agents: Sequence[str],
    answers_by_agent: Dict[str, str],
    entity_names: Iterable[str],
    context: str = "",
    grounding_weight: float = 0.55,
) -> Dict[str, float]:
    """
    Compute label-free proxy rewards r_t for 1 or more selected agents.
    - If 1 agent selected: returns pure `kg_grounding_score`.
    - If >=2 agents selected (e.g., K=2 on high-uncertainty queries): combines
      `grounding_weight * grounding + (1 - grounding_weight) * peer_agreement_f1`.
      Ungrounded or invalid answers are strongly penalized regardless of agreement.
    """
    ent_list = list(entity_names)
    groundings = {
        aid: kg_grounding_score(answers_by_agent.get(aid, ""), ent_list, context)
        for aid in selected_agents
    }

    if len(selected_agents) <= 1:
        return groundings

    rewards: Dict[str, float] = {}
    for aid in selected_agents:
        g = groundings[aid]
        if g <= 0.0:
            rewards[aid] = 0.0
            continue
        ans_a = answers_by_agent.get(aid, "")
        peer_scores = [
            f1_score(ans_a, answers_by_agent.get(other, ""))
            for other in selected_agents
            if other != aid
        ]
        agree = sum(peer_scores) / max(len(peer_scores), 1)
        rewards[aid] = max(0.0, min(1.0, grounding_weight * g + (1.0 - grounding_weight) * agree))
    return rewards
