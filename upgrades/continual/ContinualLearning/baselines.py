# -*- coding: utf-8 -*-
"""
ContinualLearning — Phase 4: Baselines for Controlled Comparison (Pure Python, 0 dependencies).

Implements the 3 standard baselines from Track #3:
  1. StaticRouterBaseline : Frozen offline preference (cannot onboard unseen agents or adapt).
  2. OnlineSGDRouter      : Parametric linear-sigmoid router updated via online SGD per query
                            (demonstrates gradient variance & catastrophic forgetting).
  3. FlatLinUCB           : Text-only contextual bandit (disjoint LinUCB over hashed query
                            features with Sherman-Morrison updates, NO KG motifs).
"""

from __future__ import annotations

import hashlib
import math
import re
from typing import Dict, List, Sequence, Tuple


def query_text_features(question: str, dim: int = 24) -> List[float]:
    """Fast, deterministic L2-normalized hashed bag-of-words feature vector."""
    vec = [0.0] * dim
    toks = re.findall(r"[a-z0-9]+", (question or "").lower())
    grams = list(toks) + [f"{toks[i]}_{toks[i+1]}" for i in range(len(toks) - 1)]
    for g in grams:
        h = int(hashlib.md5(g.encode("utf-8")).hexdigest()[:8], 16)
        idx = h % (dim - 1)
        sign = 1.0 if ((h >> 8) & 1) == 0 else -1.0
        vec[idx] += sign
    norm = math.sqrt(sum(v * v for v in vec))
    if norm > 1e-9:
        vec = [v / norm for v in vec]
    vec[-1] = 1.0  # bias term
    return vec


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _matvec(M: List[List[float]], x: Sequence[float]) -> List[float]:
    return [sum(row[j] * x[j] for j in range(len(x))) for row in M]


def _eye(d: int, scale: float = 1.0) -> List[List[float]]:
    return [[scale if i == j else 0.0 for j in range(d)] for i in range(d)]


class StaticRouterBaseline:
    """Frozen offline router: ranks agents by fixed offline train performance, never updates."""

    def __init__(self, agent_ids: Sequence[str]) -> None:
        self.agent_ids = list(agent_ids)
        self.scores: Dict[str, float] = {a: 0.5 for a in self.agent_ids}

    def fit_offline(self, rewards_list: Sequence[Dict[str, float]]) -> None:
        if not rewards_list:
            return
        for a in self.agent_ids:
            vals = [r[a] for r in rewards_list if a in r]
            self.scores[a] = sum(vals) / max(len(vals), 1)

    def select_top_k(self, k: int = 1) -> List[Tuple[str, float]]:
        ranked = sorted(self.scores.items(), key=lambda x: x[1], reverse=True)
        return ranked[: max(1, int(k))]


class OnlineSGDRouter:
    """
    Parametric router (linear-sigmoid per agent) trained offline on query features
    and updated online via per-query SGD (tests stability & catastrophic forgetting).
    """

    def __init__(
        self,
        agent_ids: Sequence[str],
        dim: int = 24,
        lr_offline: float = 0.15,
        lr_online: float = 0.30,
        l2: float = 1e-3,
    ) -> None:
        self.agent_ids = list(agent_ids)
        self.dim = int(dim)
        self.lr_offline = float(lr_offline)
        self.lr_online = float(lr_online)
        self.l2 = float(l2)
        self.W: Dict[str, List[float]] = {a: [0.0] * self.dim for a in self.agent_ids}

    @staticmethod
    def _sigmoid(z: float) -> float:
        z = max(-20.0, min(20.0, z))
        return 1.0 / (1.0 + math.exp(-z))

    def register_agent(self, agent_id: str) -> None:
        if agent_id not in self.W:
            self.agent_ids.append(agent_id)
            self.W[agent_id] = [0.0] * self.dim

    def fit_offline(self, items: Sequence[Tuple[str, Dict[str, float]]], epochs: int = 5) -> None:
        for _ in range(epochs):
            for question, rewards in items:
                x = query_text_features(question, self.dim)
                for a in self.agent_ids:
                    if a not in rewards:
                        continue
                    w = self.W[a]
                    p = self._sigmoid(_dot(w, x))
                    err = p - float(rewards[a])
                    lr = self.lr_offline
                    l2 = self.l2
                    for j in range(self.dim):
                        w[j] -= lr * (err * x[j] + l2 * w[j])

    def select_top_k(self, question: str, k: int = 1) -> List[Tuple[str, float]]:
        x = query_text_features(question, self.dim)
        scored = [(a, self._sigmoid(_dot(self.W[a], x))) for a in self.agent_ids]
        scored.sort(key=lambda t: t[1], reverse=True)
        return scored[: max(1, int(k))]

    def update_online(self, question: str, agent_id: str, reward: float) -> None:
        if agent_id not in self.W:
            self.register_agent(agent_id)
        x = query_text_features(question, self.dim)
        w = self.W[agent_id]
        p = self._sigmoid(_dot(w, x))
        err = p - float(reward)
        lr = self.lr_online
        l2 = self.l2
        for j in range(self.dim):
            w[j] -= lr * (err * x[j] + l2 * w[j])


class FlatLinUCB:
    """
    Disjoint LinUCB contextual bandit over text-only query features (NO KG motifs).
    Uses Sherman-Morrison O(d^2) inverse updates with optional forgetting factor `decay`.
    """

    def __init__(
        self,
        agent_ids: Sequence[str],
        dim: int = 24,
        alpha_ucb: float = 0.45,
        ridge: float = 1.0,
        decay: float = 0.96,
    ) -> None:
        self.agent_ids = list(agent_ids)
        self.dim = int(dim)
        self.alpha_ucb = float(alpha_ucb)
        self.ridge = float(ridge)
        self.decay = float(decay)
        self.A_inv: Dict[str, List[List[float]]] = {}
        self.b: Dict[str, List[float]] = {}
        for a in self.agent_ids:
            self.register_agent(a)

    def register_agent(self, agent_id: str) -> None:
        if agent_id not in self.A_inv:
            if agent_id not in self.agent_ids:
                self.agent_ids.append(agent_id)
            self.A_inv[agent_id] = _eye(self.dim, 1.0 / self.ridge)
            self.b[agent_id] = [0.0] * self.dim

    def _sherman_morrison_update(self, agent_id: str, x: List[float], weight: float, reward: float, decay: float) -> None:
        Ainv = self.A_inv[agent_id]
        bvec = self.b[agent_id]
        if decay < 1.0:
            inv_d = 1.0 / max(decay, 0.5)
            for i in range(self.dim):
                row = Ainv[i]
                for j in range(self.dim):
                    row[j] = min(2.0 / self.ridge, row[j] * inv_d)
                bvec[i] *= decay

        # Rank-1 update: (A + w * x x^T)^{-1} = A^{-1} - (w * A^{-1} x x^T A^{-1}) / (1 + w * x^T A^{-1} x)
        Ax = _matvec(Ainv, x)
        denom = 1.0 + weight * _dot(x, Ax)
        if denom > 1e-9:
            scale = weight / denom
            for i in range(self.dim):
                row = Ainv[i]
                axi = Ax[i] * scale
                for j in range(self.dim):
                    row[j] -= axi * Ax[j]
        for i in range(self.dim):
            bvec[i] += weight * reward * x[i]

    def warm_start_offline(
        self,
        items: Sequence[Tuple[str, Dict[str, float]]],
        weight_scale: float = 0.10,
    ) -> None:
        for question, rewards in items:
            x = query_text_features(question, self.dim)
            for a, r in rewards.items():
                if a not in self.A_inv:
                    self.register_agent(a)
                self._sherman_morrison_update(a, x, weight=weight_scale, reward=float(r), decay=1.0)

    def select_top_k(self, question: str, k: int = 1, explore: bool = True) -> List[Tuple[str, float]]:
        x = query_text_features(question, self.dim)
        scored: List[Tuple[str, float]] = []
        for a in self.agent_ids:
            Ainv = self.A_inv[a]
            theta = _matvec(Ainv, self.b[a])
            mu = _dot(theta, x)
            Ax = _matvec(Ainv, x)
            sigma = math.sqrt(max(_dot(x, Ax), 0.0))
            score = mu + (self.alpha_ucb * sigma if explore else 0.0)
            scored.append((a, score))
        scored.sort(key=lambda t: t[1], reverse=True)
        return scored[: max(1, int(k))]

    def update(self, question: str, agent_id: str, reward: float) -> None:
        if agent_id not in self.A_inv:
            self.register_agent(agent_id)
        x = query_text_features(question, self.dim)
        self._sherman_morrison_update(agent_id, x, weight=1.0, reward=float(reward), decay=self.decay)
