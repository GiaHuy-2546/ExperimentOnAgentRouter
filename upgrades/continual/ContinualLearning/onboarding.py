# -*- coding: utf-8 -*-
"""
ContinualLearning — Phase 3A: Cold-Start Agent Onboarding (Zero Retraining).

When an unseen agent joins the pool at test time:
  1. Inductive Text Prior: encodes the agent's role/strategy/backbone description
     into the same feature space as existing agents to seed a warm prior.
  2. Micro-Probe Calibration: runs the new agent on a tiny, fixed canonical probe set
     (20-50 queries stratified evenly across KG motifs/entity-types) to initialize
     its `(agent, motif/type)` Beta edges at minimal cost.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from kg_abstract import ALL_ABSTRACT_NODES, GLOBAL_NODE, ContinualKGMemory


def _token_vec(text: str) -> Counter[str]:
    toks = re.findall(r"[a-z0-9]+", text.lower())
    return Counter(toks)


def _cosine(a: Counter[str], b: Counter[str]) -> float:
    if not a or not b:
        return 0.0
    dot = sum(v * b.get(k, 0) for k, v in a.items())
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return dot / (na * nb + 1e-9)


def agent_description_text(agent_id: str) -> str:
    """Turn an agent_id like `BACKBONE::phi3p5_mini::AGENT::cot` into rich text for inductive prior."""
    parts = agent_id.replace("::", " ").replace("_", " ").split()
    hints = {
        "raw": "direct concise retrieval fast factual lookup",
        "cot": "chain of thought multi hop step by step reasoning bridge",
        "sc": "self consistency majority voting robust numeric date",
        "mad": "debate critique compare multiple perspectives comparison",
        "react": "react reflect self critique verify relation evidence",
        "summary": "summarize consolidate dense context distractor",
        "phi3p5": "phi 3.5 mini reasoning logic instruction",
        "llama3p2": "llama 3.2 3b instruction following factual",
        "qwen2p5": "qwen 2.5 3b structured json multilingual comparison",
        "gemma2": "gemma 2 2b concise recall bridge",
    }
    extra = [v for k, v in hints.items() if k in agent_id.lower()]
    return " ".join(parts + extra)


def select_stratified_probes(
    pool_items: Sequence[Dict[str, Any]],
    n_probes: int = 30,
    abstract_nodes: Sequence[str] = ALL_ABSTRACT_NODES,
) -> List[Dict[str, Any]]:
    """
    Select a small, fixed canonical probe set stratified evenly across all KG motifs
    and entity-types so every abstract node receives calibration observations.
    """
    selected: List[Dict[str, Any]] = []
    used_idx = set()

    # Round-robin across abstract nodes to guarantee balanced motif coverage
    node_buckets: Dict[str, List[int]] = {c: [] for c in abstract_nodes}
    for idx, it in enumerate(pool_items):
        active = it["motifs"]["active_nodes"]
        for c in abstract_nodes:
            if c in active:
                node_buckets[c].append(idx)

    # Sort each bucket by motif weight descending (most canonical examples first)
    for c in abstract_nodes:
        node_buckets[c].sort(key=lambda i: pool_items[i]["motifs"]["active_nodes"].get(c, 0.0), reverse=True)

    ptr = {c: 0 for c in abstract_nodes}
    while len(selected) < min(n_probes, len(pool_items)):
        progressed = False
        for c in abstract_nodes:
            if len(selected) >= n_probes:
                break
            bucket = node_buckets[c]
            while ptr[c] < len(bucket) and bucket[ptr[c]] in used_idx:
                ptr[c] += 1
            if ptr[c] < len(bucket):
                idx = bucket[ptr[c]]
                ptr[c] += 1
                used_idx.add(idx)
                selected.append(pool_items[idx])
                progressed = True
        if not progressed:
            break

    return selected


def compute_inductive_prior(
    new_agent_id: str,
    memory: ContinualKGMemory,
    prior_strength: float = 1.5,
) -> Dict[str, Tuple[float, float]]:
    """
    Estimate initial Beta(alpha, beta) for an unseen agent by similarity-weighted
    averaging over existing agents' learned motif competence (Inductive Text Prior).
    """
    existing = [a for a in memory.agent_ids if a != new_agent_id]
    if not existing:
        return {}

    new_vec = _token_vec(agent_description_text(new_agent_id))
    sims = [(a, _cosine(new_vec, _token_vec(agent_description_text(a)))) for a in existing]
    sims.sort(key=lambda x: x[1], reverse=True)
    top_peers = sims[:4]
    sim_sum = sum(max(s, 0.05) for _, s in top_peers) or 1.0

    prior_by_node: Dict[str, Tuple[float, float]] = {}
    for c in list(memory.abstract_nodes) + [GLOBAL_NODE]:
        mean_est = sum(
            (max(s, 0.05) / sim_sum) * memory.edge_mean_and_std(peer, c)[0]
            for peer, s in top_peers
        )
        # Keep prior_strength small so uncertainty sigma remains high enough to explore!
        a_init = max(0.2, prior_strength * mean_est)
        b_init = max(0.2, prior_strength * (1.0 - mean_est))
        prior_by_node[c] = (a_init, b_init)
    return prior_by_node


def onboard_cold_start_agent(
    memory: ContinualKGMemory,
    agent_id: str,
    probe_items: Optional[Sequence[Dict[str, Any]]] = None,
    reward_fn: Optional[Callable[[Dict[str, Any], str], float]] = None,
    use_text_prior: bool = True,
    probe_weight: float = 0.45,
) -> int:
    """
    Onboard a brand-new unseen agent into `ContinualKGMemory` with ZERO GNN retraining:
      1. Register agent with Inductive Text Prior (if enabled).
      2. Run Micro-Probe Calibration on `probe_items` (if provided).

    Returns the number of probe queries executed.
    """
    prior = compute_inductive_prior(agent_id, memory) if use_text_prior else None
    memory.register_agent(agent_id, prior_by_node=prior)

    if not probe_items or reward_fn is None:
        return 0

    for item in probe_items:
        active = item["motifs"]["active_nodes"]
        r = max(0.0, min(1.0, float(reward_fn(item, agent_id))))
        # Apply scaled probe update without decaying prior
        for c, w in active.items():
            memory.alpha[agent_id][c] = memory.alpha[agent_id].get(c, memory.alpha0) + probe_weight * w * r
            memory.beta[agent_id][c] = memory.beta[agent_id].get(c, memory.beta0) + probe_weight * w * (1.0 - r)
        if memory.global_weight > 0.0:
            memory.alpha[agent_id][GLOBAL_NODE] = (
                memory.alpha[agent_id].get(GLOBAL_NODE, memory.alpha0) + probe_weight * r
            )
            memory.beta[agent_id][GLOBAL_NODE] = (
                memory.beta[agent_id].get(GLOBAL_NODE, memory.beta0) + probe_weight * (1.0 - r)
            )
    return len(probe_items)
