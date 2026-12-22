# -*- coding: utf-8 -*-
"""
Batched training of the project's routers for cross-validation.

`scripts/AgentTrainer.py` handles one graph per step and copies it to the GPU every time. Here every graph of a dataset
stays on the GPU and a whole batch goes through the model at once. The models, targets, losses and epoch selection are
unchanged: with dropout off, `forward_batch` gives the same scores as calling `model.forward` graph by graph.

One thing found on the way: PyG's HGTConv assumes that edge types arrive in the order of the model's metadata. The
released code passes them in the order of each graph file, so relation weights land on the wrong edges, and on different
ones from graph to graph. `original` keeps that behaviour, `original_fixed` and `upgraded` pass the right order.
"""
import random
import time
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from .model import BipartiteGraphRouter, QueryMLPRouter, RouterGNN, build_router_model
from .routing_utils import INVALID_VOTE_ANSWERS, normalized_agent_cost_vector, parse_backbone_role
from .text_utils import canon_for_match, exact_match, f1_score

# --------------------------------------------------------------------------------------------------
# Router configurations: the released one, and the project's upgraded one with its two simpler baselines.
# --------------------------------------------------------------------------------------------------
_UPGRADED_TRAIN = dict(
    lr=3e-4, epochs=20, batch=8, cosine=True, kl="sum", task_kl=0.3, tau=0.20, disagreement=True, val_metric="expected_f1",
)
_ORIGINAL_TRAIN = dict(
    lr=1e-4, epochs=10, batch=1, cosine=False, kl="batchmean", task_kl=1.0, tau=0.25, disagreement=False,
    val_metric="vote_f1", type_ce=0.0, bb_entropy=0.0, cost=0.0,
)
_UPGRADED_MODEL = dict(struct=True, factorized=True, online_type=True, learnable_temp=True, use_residual=True)
SPECS: Dict[str, Dict[str, object]] = {
    "original": dict(arch="router_gnn", graph="original", model=dict(use_instance_norm=True), **_ORIGINAL_TRAIN),
    "original_fixed": dict(
        arch="router_gnn", graph="original", model=dict(use_instance_norm=True, fix_edge_order=True), **_ORIGINAL_TRAIN,
    ),
    "upgraded": dict(
        arch="router_gnn", graph="upgraded", model=dict(fix_edge_order=True, **_UPGRADED_MODEL),
        type_ce=0.25, bb_entropy=0.06, cost=0.08, **_UPGRADED_TRAIN,
    ),
    "bipartite": dict(
        arch="bipartite_gnn", graph="upgraded", model=dict(factorized=True, learnable_temp=True, use_residual=True),
        type_ce=0.0, bb_entropy=0.05, cost=0.0, **_UPGRADED_TRAIN,
    ),
    "mlp": dict(
        arch="query_mlp", graph="upgraded", model=dict(learnable_temp=True),
        type_ce=0.0, bb_entropy=0.05, cost=0.0, **_UPGRADED_TRAIN,
    ),
}


# --------------------------------------------------------------------------------------------------
# Graphs of one dataset, kept on the training device
# --------------------------------------------------------------------------------------------------
class GraphBatch:
    def __init__(self, x, struct, edges, size, type_ids):
        self.x, self.struct, self.edges, self.size, self.type_ids = x, struct, edges, size, type_ids


class GraphBank:
    """All graphs of one dataset in a few big tensors. `batch(ids)` cuts out any set of graphs without leaving the device."""

    NODE_TYPES = ("question", "entity", "agent")

    def __init__(self, graphs: Sequence, device, type_index: Optional[Dict[str, int]] = None):
        self.device, self.n = device, len(graphs)
        self.agent_names = [str(a) for a in graphs[0].agent_names]
        if any([str(a) for a in g.agent_names] != self.agent_names for g in graphs):
            raise ValueError("All graphs of one bank must share the same agent list.")
        self.edge_types = sorted({et for g in graphs for et in g.edge_types})
        self.node_types = sorted({nt for g in graphs for nt in g.node_types})
        self.x, self.ptr = {}, {}
        for nt in self.NODE_TYPES:
            self.x[nt] = torch.cat([g[nt].x for g in graphs]).float().to(device)
            self.ptr[nt] = np.concatenate([[0], np.cumsum([g[nt].x.size(0) for g in graphs])])
        self.struct = None
        if all("struct_feat" in g["entity"] for g in graphs):
            self.struct = torch.cat([g["entity"].struct_feat for g in graphs]).float().to(device)
        self.edge, self.edge_ptr = {}, {}
        for et in self.edge_types:
            parts = [g[et].edge_index if et in g.edge_types else torch.zeros((2, 0), dtype=torch.long) for g in graphs]
            self.edge[et] = torch.cat(parts, dim=1).to(device)
            self.edge_ptr[et] = np.concatenate([[0], np.cumsum([p.size(1) for p in parts])])
        self.file_order = [[et for et in g.edge_types if g[et].edge_index.numel()] for g in graphs]
        ids = [(type_index or {}).get(str(getattr(g, "question_type", "") or "").strip().lower(), -1) for g in graphs]
        self.type_ids = torch.tensor(ids, dtype=torch.long, device=device)

    @property
    def metadata(self):
        return self.node_types, self.edge_types

    @property
    def in_dim(self) -> int:
        return int(self.x["question"].size(-1))

    def batch(self, ids: Sequence[int]) -> GraphBatch:
        """A single graph keeps the edge order of its file, a larger batch uses the metadata order."""
        ids = list(ids)
        x = {nt: torch.cat([self.x[nt][self.ptr[nt][i]:self.ptr[nt][i + 1]] for i in ids]) for nt in self.NODE_TYPES}
        struct = None
        if self.struct is not None:
            p = self.ptr["entity"]
            struct = torch.cat([self.struct[p[i]:p[i + 1]] for i in ids])
        shift = {nt: np.concatenate([[0], np.cumsum([self.ptr[nt][i + 1] - self.ptr[nt][i] for i in ids])]) for nt in self.NODE_TYPES}
        edges = {}
        for et in (self.file_order[ids[0]] if len(ids) == 1 else self.edge_types):
            e, p = self.edge[et], self.edge_ptr[et]
            parts = [e[:, p[i]:p[i + 1]] for i in ids]
            counts = [int(p[i + 1] - p[i]) for i in ids]
            if sum(counts) == 0:
                continue
            if len(ids) == 1:
                edges[et] = parts[0]
                continue
            off = np.stack([shift[et[0]][:-1], shift[et[2]][:-1]])
            off = torch.from_numpy(np.repeat(off, counts, axis=1)).to(self.device, non_blocking=True)
            edges[et] = torch.cat(parts, dim=1) + off
        t = self.type_ids[ids[0]:ids[0] + 1] if len(ids) == 1 else self.type_ids[torch.tensor(ids, device=self.device)]
        return GraphBatch(x, struct, edges, len(ids), t)


# --------------------------------------------------------------------------------------------------
# Forward pass for a batch: returns [graphs, agents] scores
# --------------------------------------------------------------------------------------------------
def _agent_ids(model, agent_names: Sequence[str], device):
    cached = getattr(model, "_fast_agent_ids", None)
    if cached is None:
        bb, ro = [], []
        for name in agent_names:
            b, r = parse_backbone_role(name)
            bb.append(model._bb2id[RouterGNN._norm(b)])
            ro.append(model._role2id[RouterGNN._norm(r)])
        cached = (torch.tensor(bb, device=device), torch.tensor(ro, device=device))
        model._fast_agent_ids = cached
    return cached


def _factor_scores(model, qx, agent_names, device):
    bb, ro = _agent_ids(model, agent_names, device)
    s_bb = model.bb_scorer(model.dropout(torch.tanh(model.bb_head_q(qx) * model.bb_head_e(model.bb_emb(bb))))).squeeze(-1)
    s_ro = model.role_scorer(model.dropout(torch.tanh(model.role_head_q(qx) * model.role_head_e(model.role_emb(ro))))).squeeze(-1)
    return model.alpha_bb * s_bb + model.alpha_role * s_ro


def forward_batch(model, b: GraphBatch, agent_names: Sequence[str]) -> Dict[str, Optional[torch.Tensor]]:
    n, n_ag, dev = b.size, len(agent_names), b.x["question"].device

    if isinstance(model, QueryMLPRouter):
        logits = model.net(b.x["question"])
        if model.learnable_temp:
            logits = logits * torch.exp(model.log_logit_scale).clamp(0.25, 6.0)
        return {"logits": logits, "task_logits": None, "type_logits": None}

    if isinstance(model, BipartiteGraphRouter):
        out = {"question": model.lin_q(b.x["question"]), "agent": model.lin_a(b.x["agent"])}
        a_idx = torch.arange(n * n_ag, device=dev)
        q_idx = torch.arange(n, device=dev).repeat_interleave(n_ag)
        ei = {("question", "q2agent", "agent"): torch.stack([q_idx, a_idx]),
              ("agent", "q2agent_rev", "question"): torch.stack([a_idx, q_idx])}
        for li, conv in enumerate(model.convs):
            nxt = conv(out, ei)
            if model.use_residual:
                out = {k: model.norms[li][k](out[k] + model.dropout(nxt[k])) for k in out}
            else:
                out = {k: model.dropout(nxt[k]) for k in out}
        qx, a = out["question"].unsqueeze(1), out["agent"].view(n, n_ag, -1)
        logits = model.scorer(model.dropout(torch.tanh(model.head_q(qx) * model.head_a(a)))).squeeze(-1)
        if model.factorized:
            logits = logits + _factor_scores(model, qx, agent_names, dev)
        if model.learnable_temp:
            logits = logits * torch.exp(model.log_logit_scale).clamp(0.25, 6.0)
        return {"logits": logits, "task_logits": None, "type_logits": None}

    e = model.lin_e(b.x["entity"])
    if model.lin_e_struct is not None and b.struct is not None:
        e = e + model.lin_e_struct(b.struct)
    x = {"question": model.lin_q(b.x["question"]), "entity": e, "agent": model.lin_a(b.x["agent"])}
    x = model._run_convs(x, b.edges, device_str=dev.type)
    q, a = x["question"], x["agent"].view(n, n_ag, -1)
    qx, ah = q.unsqueeze(1), model.head_a(a)
    logits = model.scorer(model.dropout(torch.tanh(model.head_q(qx) * ah))).squeeze(-1)
    if model.factorized:
        logits = logits + _factor_scores(model, qx, agent_names, dev)

    type_logits = model.task_head(q)
    if model.online_type:
        t_vec = F.softmax(type_logits, dim=-1) @ model.type_emb.weight
    else:
        known = b.type_ids >= 0
        t_vec = torch.where(known.unsqueeze(-1), model.type_emb(b.type_ids.clamp(min=0)), model.type_proj(q))
    task_logits = model.scorer_t(model.dropout(torch.tanh(model.head_t(t_vec).unsqueeze(1) * ah))).squeeze(-1)
    if model.online_type:
        logits = logits + model.gamma_task * task_logits
    if model.learnable_temp:
        logits = logits * torch.exp(model.log_logit_scale).clamp(0.25, 6.0)
    elif model.use_instance_norm:
        logits = (logits - logits.mean(-1, keepdim=True)) / (logits.std(-1, unbiased=False, keepdim=True) + 1e-6)
    return {"logits": logits, "task_logits": task_logits, "type_logits": type_logits}


# --------------------------------------------------------------------------------------------------
# Answers as tensors: F1 of every agent, and the weighted vote without Python loops
# --------------------------------------------------------------------------------------------------
class AnswerTable:
    """`answers[i][j]` is the reply of agent j to question i."""

    def __init__(self, answers: Sequence[Sequence[str]], gold: Sequence[str], device="cpu"):
        n, m = len(answers), len(answers[0])
        f1, em = np.zeros((n, m), np.float32), np.zeros((n, m), np.float32)
        bucket = np.full((n, m), m, np.int64)              # column m collects replies that are not allowed to vote
        first = np.zeros((n, m + 1), np.int64)
        for i, row in enumerate(answers):
            seen: Dict[str, int] = {}
            score: Dict[str, tuple] = {}
            for j, ans in enumerate(row):
                key = canon_for_match(ans)
                if key not in score:
                    score[key] = (f1_score(ans, gold[i]), exact_match(ans, gold[i]))
                f1[i, j], em[i, j] = score[key]
                if key in INVALID_VOTE_ANSWERS:
                    continue
                if key not in seen:
                    seen[key] = len(seen)
                    first[i, seen[key]] = j
                bucket[i, j] = seen[key]
        self.f1 = torch.from_numpy(f1).to(device)
        self.em = torch.from_numpy(em).to(device)
        self.bucket = torch.from_numpy(bucket).to(device)
        self.first = torch.from_numpy(first).to(device)
        self.m = m

    def vote(self, weights: torch.Tensor, ids: Optional[torch.Tensor] = None, metric: str = "f1") -> torch.Tensor:
        """Score of the weighted-vote answer. Equal buckets share the point, so a tie never favours one agent's position."""
        bucket = self.bucket if ids is None else self.bucket[ids]
        first = self.first if ids is None else self.first[ids]
        table = (self.f1 if metric == "f1" else self.em) if ids is None else (self.f1 if metric == "f1" else self.em)[ids]
        mass = torch.zeros(bucket.size(0), self.m + 1, device=bucket.device, dtype=weights.dtype).scatter_add_(1, bucket, weights)
        mass = mass[:, : self.m]
        best = mass.max(1, keepdim=True).values
        win = ((mass >= best - 1e-6 * best.abs().clamp(min=1e-6)) & (best > 0)).float()
        score = torch.gather(table, 1, first[:, : self.m])
        return (win * score).sum(1) / win.sum(1).clamp(min=1.0)


# --------------------------------------------------------------------------------------------------
# Loss and training loop
# --------------------------------------------------------------------------------------------------
def soft_targets(f1: torch.Tensor, tau: float, eps: float = 1e-3) -> torch.Tensor:
    p = torch.softmax(f1 / tau, dim=-1)
    p = torch.where((f1 <= 0).all(-1, keepdim=True), torch.full_like(p, 1.0 / f1.size(-1)), p)
    p = (1 - eps) * p + eps / f1.size(-1)
    return p / p.sum(-1, keepdim=True)


def _kl(logits: torch.Tensor, target: torch.Tensor, mode: str) -> torch.Tensor:
    if mode == "sum":
        return (target * (target.log() - F.log_softmax(logits, -1))).sum(-1)
    # The released code calls `batchmean` on a single vector, which divides by the number of agents.
    return (target * (target.log() - torch.log(torch.softmax(logits, -1) + 1e-9))).sum(-1) / logits.size(-1)


class Router:
    """One router trained on one split of one dataset."""

    def __init__(self, spec: Dict[str, object], bank: GraphBank, table: AnswerTable, agent_names: Sequence[str],
                 dataset: str, seed: int, costs: Optional[Dict[str, float]] = None, epochs: Optional[int] = None):
        self.spec, self.bank, self.table, self.names = spec, bank, table, list(agent_names)
        self.dev, self.epochs = bank.device, int(epochs or spec["epochs"])
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        self.rng = random.Random(seed)

        bbs = sorted({RouterGNN._norm(parse_backbone_role(a)[0]) for a in self.names})
        roles = sorted({RouterGNN._norm(parse_backbone_role(a)[1]) for a in self.names})
        cfg = dict(spec["model"])
        struct = int(bank.struct.size(-1)) if cfg.pop("struct", False) and bank.struct is not None else 0
        shape = dict(in_dim=bank.in_dim, hid_dim=256, dropout=0.2, dataset_name=dataset, **cfg)
        if spec["arch"] == "query_mlp":
            shape.update(num_agents=len(self.names))
        else:
            shape.update(num_layers=2, metadata=bank.metadata, num_backbones=len(bbs), num_roles=len(roles),
                         bb_vocab=bbs, role_vocab=roles, struct_feat_dim=struct)
        self.model = build_router_model(str(spec["arch"]), **shape).to(self.dev)
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=float(spec["lr"]), weight_decay=1e-4, fused=self.dev.type == "cuda")
        self.sched = None
        if spec["cosine"] and self.epochs > 1:
            self.sched = torch.optim.lr_scheduler.CosineAnnealingLR(self.opt, T_max=self.epochs, eta_min=float(spec["lr"]) * 0.05)

        f1 = table.f1
        self.target = soft_targets(f1, float(spec["tau"]))
        spread = f1.max(1).values - f1.min(1).values
        self.weight = torch.where(spread < 1e-4, torch.zeros_like(spread), spread.clamp(min=0.25)) if spec["disagreement"] else torch.ones_like(spread)
        self.weight_cpu = self.weight.tolist()
        self.cost = torch.tensor(normalized_agent_cost_vector(self.names, costs), device=self.dev)
        self.bb_of = torch.tensor([bbs.index(RouterGNN._norm(parse_backbone_role(a)[0])) for a in self.names], device=self.dev)
        self.n_bb = len(bbs)

    def _loss(self, ids: List[int]) -> torch.Tensor:
        s = self.spec
        b = self.bank.batch(ids)
        out = forward_batch(self.model, b, self.names)
        idx = torch.tensor(ids, device=self.dev)
        w, tgt, logits = self.weight[idx], self.target[idx], out["logits"]
        probs = torch.softmax(logits, -1)
        loss = _kl(logits, tgt, str(s["kl"]))
        if out["task_logits"] is not None:
            loss = loss + float(s["task_kl"]) * _kl(out["task_logits"], tgt, str(s["kl"]))
        loss = w * loss
        if s["type_ce"] and out["type_logits"] is not None:
            known = b.type_ids >= 0
            ce = F.cross_entropy(out["type_logits"], b.type_ids.clamp(min=0), label_smoothing=0.05, reduction="none")
            loss = loss + float(s["type_ce"]) * ce * known
        if s["bb_entropy"]:
            mass = torch.zeros(len(ids), self.n_bb, device=self.dev).index_add_(1, self.bb_of, probs)
            loss = loss - w * float(s["bb_entropy"]) * -(mass * (mass + 1e-9).log()).sum(-1)
        if s["cost"]:
            loss = loss + float(s["cost"]) * (probs * self.cost).sum(-1)
        return loss.sum() / int(s["batch"])

    def fit(self, train_ids: Sequence[int], val_ids: Sequence[int]) -> Dict[str, object]:
        s, bs = self.spec, int(self.spec["batch"])
        # The released trainer skips questions on which every agent scores the same, unless another loss term uses them.
        ids = [i for i in train_ids if self.weight_cpu[i] > 0 or s["type_ce"] or s["cost"]]
        best, best_state, best_ep, curve, seconds = -1.0, None, 0, [], []
        params = list(self.model.parameters())
        for ep in range(1, self.epochs + 1):
            t0 = time.time()
            self.model.train()
            self.rng.shuffle(ids)
            for k in range(0, len(ids), bs):
                self.opt.zero_grad(set_to_none=True)
                self._loss(ids[k:k + bs]).backward()
                torch.nn.utils.clip_grad_norm_([p for p in params if p.grad is not None], 1.0)
                self.opt.step()
            if self.sched is not None:
                self.sched.step()
            probs = self.predict(val_ids)
            vi = torch.tensor(list(val_ids), device=self.dev)
            if s["val_metric"] == "expected_f1":
                score = float((probs * self.table.f1[vi]).sum(1).mean())
            else:
                score = float(self.table.vote(probs, vi).mean())
            curve.append(round(score, 5))
            seconds.append(round(time.time() - t0, 2))
            if score > best + 1e-12:
                best, best_ep = score, ep
                best_state = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
        if best_state is not None:
            self.model.load_state_dict(best_state)
        return {"best_epoch": best_ep, "best_val": round(best, 5), "curve": curve, "questions": len(ids), "epoch_seconds": seconds}

    @torch.no_grad()
    def predict(self, ids: Sequence[int], batch: int = 64) -> torch.Tensor:
        self.model.eval()
        ids = list(ids)
        if isinstance(self.model, RouterGNN) and not self.model.fix_edge_order:
            batch = 1                                       # the released behaviour depends on each graph's own file
        return torch.cat([torch.softmax(forward_batch(self.model, self.bank.batch(ids[k:k + batch]), self.names)["logits"], -1)
                          for k in range(0, len(ids), batch)])


# --------------------------------------------------------------------------------------------------
# Folds
# --------------------------------------------------------------------------------------------------
def make_folds(groups: Sequence[str], k: int = 5, seed: int = 42) -> np.ndarray:
    """Fold of every question. Questions about the same passage always stay in the same fold."""
    order = sorted(set(groups))
    random.Random(seed).shuffle(order)
    size: Dict[str, int] = {}
    for g in groups:
        size[g] = size.get(g, 0) + 1
    order.sort(key=lambda g: -size[g])
    load, fold = [0] * k, {}
    for g in order:
        j = min(range(k), key=lambda t: load[t])
        fold[g] = j
        load[j] += size[g]
    return np.array([fold[g] for g in groups])


def split_fold(folds: np.ndarray, groups: Sequence[str], k: int, val_share: float = 0.125, seed: int = 42):
    """(train, val, test) question ids of fold k. The validation part is only used to choose the epoch."""
    test = [i for i in range(len(folds)) if folds[i] == k]
    rest = [i for i in range(len(folds)) if folds[i] != k]
    names = sorted({groups[i] for i in rest})
    random.Random(seed * 1000 + k).shuffle(names)
    need, val_groups, count = max(1, int(round(val_share * len(rest)))), set(), 0
    per = {}
    for i in rest:
        per[groups[i]] = per.get(groups[i], 0) + 1
    for g in names:
        if count >= need:
            break
        val_groups.add(g)
        count += per[g]
    val = [i for i in rest if groups[i] in val_groups]
    train = [i for i in rest if groups[i] not in val_groups]
    return train, val, test
