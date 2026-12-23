# -*- coding: utf-8 -*-
"""
kg_abstract.memory — Hierarchical Non-Parametric Beta KG Memory (Contextual Graph Bandit).

Maintains discounted Beta(alpha, beta) competence statistics on abstract
`(agent, motif/entity-type)` edges PLUS an optional hierarchical `GLOBAL` root node
that accelerates convergence on short streams while preserving motif specialization:

  Scoring (UCB or Thompson Sampling):
      score(a | q, G_t) = mu(a | q, G_t) + gamma * sigma(a | G_t)

  Continual Discounted Beta Update (decay lambda in (0, 1]):
      alpha_{a,c} <- lambda * alpha_{a,c} + w_c * r_t
      beta_{a,c}  <- lambda * beta_{a,c}  + w_c * (1 - r_t)
"""

from __future__ import annotations

import math
import random
from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from .motifs import ALL_ABSTRACT_NODES

GLOBAL_NODE = "ROOT::GLOBAL"


class ContinualKGMemory:
    """
    Mutable Beta(alpha, beta) memory over `(agent_id, abstract_node)` edges.
    Supports:
      - Zero-retraining online updates with exponential forgetting factor `decay` (lambda)
      - Hierarchical `ROOT::GLOBAL` prior (`global_weight`) for fast adaptation + motif specialization
      - Dynamic onboarding of cold-start agents at any step (`register_agent`)
      - Uncertainty-aware UCB or Thompson Sampling scoring
      - Optional fusion with a frozen offline `RouterGNN` prior (`gnn_weight`)
    """

    def __init__(
        self,
        agent_ids: Sequence[str],
        abstract_nodes: Sequence[str] = ALL_ABSTRACT_NODES,
        alpha0: float = 1.0,
        beta0: float = 1.0,
        decay: float = 0.95,
        gamma: float = 0.35,
        gnn_weight: float = 0.0,
        global_weight: float = 0.35,
        strategy: str = "ucb",  # "ucb" | "thompson"
        seed: int = 42,
    ) -> None:
        self.agent_ids: List[str] = list(agent_ids)
        self.abstract_nodes: List[str] = list(abstract_nodes)
        self.alpha0 = float(alpha0)
        self.beta0 = float(beta0)
        self.decay = float(decay)
        self.gamma = float(gamma)
        self.gnn_weight = float(gnn_weight)
        self.global_weight = max(0.0, min(1.0, float(global_weight)))
        self.strategy = strategy.lower().strip()
        self._rng = random.Random(seed)

        # Edge memory: alpha[agent_id][node_id], beta[agent_id][node_id]
        self.alpha: Dict[str, Dict[str, float]] = {}
        self.beta: Dict[str, Dict[str, float]] = {}
        self.update_counts: Dict[str, int] = defaultdict(int)

        for aid in self.agent_ids:
            self.register_agent(aid)

    def register_agent(
        self,
        agent_id: str,
        init_alpha: Optional[float] = None,
        init_beta: Optional[float] = None,
        prior_by_node: Optional[Dict[str, Tuple[float, float]]] = None,
    ) -> None:
        """Add a new (possibly cold-start) agent with zero GNN retraining."""
        if agent_id not in self.agent_ids:
            self.agent_ids.append(agent_id)
        a0 = self.alpha0 if init_alpha is None else float(init_alpha)
        b0 = self.beta0 if init_beta is None else float(init_beta)
        self.alpha[agent_id] = {c: a0 for c in self.abstract_nodes}
        self.beta[agent_id] = {c: b0 for c in self.abstract_nodes}
        self.alpha[agent_id][GLOBAL_NODE] = a0
        self.beta[agent_id][GLOBAL_NODE] = b0

        if prior_by_node:
            for c, (pa, pb) in prior_by_node.items():
                self.alpha[agent_id][c] = float(pa)
                self.beta[agent_id][c] = float(pb)

    def edge_mean_and_std(self, agent_id: str, node_id: str) -> Tuple[float, float]:
        """Posterior mean and epistemic std of Beta(alpha, beta) on edge (agent, node)."""
        a = self.alpha.get(agent_id, {}).get(node_id, self.alpha0)
        b = self.beta.get(agent_id, {}).get(node_id, self.beta0)
        total = a + b
        mean = a / total
        var = (a * b) / (total * total * (total + 1.0))
        return mean, math.sqrt(max(var, 0.0))

    def score_agents(
        self,
        active_nodes: Dict[str, float],
        gnn_priors: Optional[Dict[str, float]] = None,
        candidate_agents: Optional[Sequence[str]] = None,
        explore: bool = True,
    ) -> List[Tuple[str, float, float, float]]:
        """
        Score all candidate agents for the current query.

        Returns sorted list of `(agent_id, final_score, mu, sigma)` descending by `final_score`.
        """
        agents = list(candidate_agents) if candidate_agents is not None else self.agent_ids
        if not active_nodes:
            active_nodes = {GLOBAL_NODE: 1.0}

        w_sum = sum(active_nodes.values()) or 1.0
        norm_nodes = [(c, w / w_sum) for c, w in active_nodes.items()]

        norm_gnn: Dict[str, float] = {}
        if gnn_priors and self.gnn_weight > 0.0:
            vals = [float(gnn_priors.get(a, 0.0)) for a in agents]
            v_min, v_max = min(vals), max(vals)
            span = (v_max - v_min) if (v_max - v_min) > 1e-9 else 1.0
            for a in agents:
                norm_gnn[a] = (float(gnn_priors.get(a, 0.0)) - v_min) / span

        scored: List[Tuple[str, float, float, float]] = []
        gw = self.global_weight
        for aid in agents:
            mu_motif = 0.0
            sigma_motif = 0.0
            ts_motif = 0.0

            for c, w in norm_nodes:
                a = self.alpha.get(aid, {}).get(c, self.alpha0)
                b = self.beta.get(aid, {}).get(c, self.beta0)
                mean, std = self.edge_mean_and_std(aid, c)
                mu_motif += w * mean
                sigma_motif += w * std
                if explore and self.strategy == "thompson":
                    ts_motif += w * self._rng.betavariate(max(a, 1e-3), max(b, 1e-3))

            # Blend with hierarchical ROOT::GLOBAL node when enabled
            if gw > 0.0 and GLOBAL_NODE not in active_nodes:
                g_mean, g_std = self.edge_mean_and_std(aid, GLOBAL_NODE)
                mu_mem = (1.0 - gw) * mu_motif + gw * g_mean
                sigma_mem = (1.0 - gw) * sigma_motif + gw * g_std
                if explore and self.strategy == "thompson":
                    ga = self.alpha.get(aid, {}).get(GLOBAL_NODE, self.alpha0)
                    gb = self.beta.get(aid, {}).get(GLOBAL_NODE, self.beta0)
                    ts_sample = (1.0 - gw) * ts_motif + gw * self._rng.betavariate(max(ga, 1e-3), max(gb, 1e-3))
                else:
                    ts_sample = ts_motif
            else:
                mu_mem = mu_motif
                sigma_mem = sigma_motif
                ts_sample = ts_motif

            if norm_gnn and self.gnn_weight > 0.0:
                eta = self.gnn_weight
                mu = (1.0 - eta) * mu_mem + eta * norm_gnn[aid]
            else:
                mu = mu_mem

            if not explore:
                score = mu
            elif self.strategy == "thompson":
                score = (1.0 - self.gnn_weight) * ts_sample + self.gnn_weight * norm_gnn.get(aid, 0.0)
            else:
                score = mu + self.gamma * sigma_mem

            scored.append((aid, score, mu, sigma_mem))

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored

    def select_top_k(
        self,
        active_nodes: Dict[str, float],
        k: int = 1,
        gnn_priors: Optional[Dict[str, float]] = None,
        candidate_agents: Optional[Sequence[str]] = None,
        explore: bool = True,
    ) -> List[Tuple[str, float, float, float]]:
        ranked = self.score_agents(
            active_nodes=active_nodes,
            gnn_priors=gnn_priors,
            candidate_agents=candidate_agents,
            explore=explore,
        )
        return ranked[: max(1, int(k))]

    def update(
        self,
        agent_id: str,
        active_nodes: Dict[str, float],
        reward: float,
        apply_decay: bool = True,
    ) -> None:
        """
        Discounted Beta update on all active `(agent_id, c)` edges + `ROOT::GLOBAL`:
            alpha_{a,c} <- lambda * alpha_{a,c} + w_c * r_t
            beta_{a,c}  <- lambda * beta_{a,c}  + w_c * (1 - r_t)
        """
        if agent_id not in self.alpha:
            self.register_agent(agent_id)

        r = max(0.0, min(1.0, float(reward)))
        lam = self.decay if apply_decay else 1.0

        for c, w in active_nodes.items():
            if c not in self.alpha[agent_id]:
                self.alpha[agent_id][c] = self.alpha0
                self.beta[agent_id][c] = self.beta0
            self.alpha[agent_id][c] = max(0.05, lam * self.alpha[agent_id][c] + w * r)
            self.beta[agent_id][c] = max(0.05, lam * self.beta[agent_id][c] + w * (1.0 - r))

        # Always update hierarchical GLOBAL node with full weight 1.0
        if self.global_weight > 0.0 and GLOBAL_NODE not in active_nodes:
            self.alpha[agent_id][GLOBAL_NODE] = max(
                0.05, lam * self.alpha[agent_id].get(GLOBAL_NODE, self.alpha0) + r
            )
            self.beta[agent_id][GLOBAL_NODE] = max(
                0.05, lam * self.beta[agent_id].get(GLOBAL_NODE, self.beta0) + (1.0 - r)
            )

        self.update_counts[agent_id] += 1

    def warm_start_offline(
        self,
        samples: Iterable[Tuple[Dict[str, float], Dict[str, float]]],
        weight_scale: float = 0.15,
    ) -> None:
        """
        Seed initial Beta(alpha, beta) statistics from offline training records
        (each record is `(active_nodes, {agent_id: f1_reward})`) without any GNN backprop.
        """
        for active_nodes, rewards_by_agent in samples:
            for aid, r in rewards_by_agent.items():
                if aid not in self.alpha:
                    self.register_agent(aid)
                r_clamped = max(0.0, min(1.0, float(r)))
                for c, w in active_nodes.items():
                    if c not in self.alpha[aid]:
                        self.alpha[aid][c] = self.alpha0
                        self.beta[aid][c] = self.beta0
                    self.alpha[aid][c] += weight_scale * w * r_clamped
                    self.beta[aid][c] += weight_scale * w * (1.0 - r_clamped)
                if self.global_weight > 0.0:
                    self.alpha[aid][GLOBAL_NODE] = (
                        self.alpha[aid].get(GLOBAL_NODE, self.alpha0) + weight_scale * r_clamped
                    )
                    self.beta[aid][GLOBAL_NODE] = (
                        self.beta[aid].get(GLOBAL_NODE, self.beta0) + weight_scale * (1.0 - r_clamped)
                    )

    def top_agents_per_motif(self, top_n: int = 3) -> Dict[str, List[Tuple[str, float]]]:
        out: Dict[str, List[Tuple[str, float]]] = {}
        for c in self.abstract_nodes:
            ranked = sorted(
                ((aid, self.edge_mean_and_std(aid, c)[0]) for aid in self.agent_ids),
                key=lambda x: x[1],
                reverse=True,
            )
            out[c] = ranked[:top_n]
        return out
