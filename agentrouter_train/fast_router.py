# -*- coding: utf-8 -*-
"""
Training many of the project's routers at once, for cross-validation.

The released settings take one optimizer step per question, which leaves a GPU almost idle: five folds with three seeds
would be fifteen long trainings in a row. Here those fifteen routers share every pass. Their weights sit side by side with
a leading [routers] dimension, and each one keeps its own questions, their order, gradient clipping, Adam state and best
epoch, so the result is the same as training them one after the other. The graphs of a dataset stay on the GPU.

`RouterGroup.check` compares the scores with `model.forward` of the released classes.

One thing found on the way: PyG's HGTConv assumes that edge types arrive in the order of the model's metadata. The
released code passes them in the order of each graph file, so most edges use the relation weight of another edge type.
`original` keeps that behaviour, `original_fixed` and `upgraded` use the right order.
"""
import math
import random
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.utils import softmax
from torch_geometric.utils.sparse import index2ptr

from .model import BipartiteGraphRouter, QueryMLPRouter, RouterGNN, build_router_model
from .routing_utils import INVALID_VOTE_ANSWERS, normalized_agent_cost_vector, parse_backbone_role
from .text_utils import canon_for_match, exact_match, f1_score

HEADS = 2                   # attention heads of the HGT layers in both graph routers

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
    # The released router on E5 embeddings with entities chosen by an LLM, the same in both languages. The original graph is
    # BERT and LLM-chosen in English, E5 and chosen by a formula in Vietnamese.
    "original_e5": dict(arch="router_gnn", graph="original_e5", model=dict(use_instance_norm=True), **_ORIGINAL_TRAIN),
    "original_e5_fixed": dict(
        arch="router_gnn", graph="original_e5", model=dict(use_instance_norm=True, fix_edge_order=True), **_ORIGINAL_TRAIN,
    ),
    # The released router with the agent-entity edges of a formula instead of LLM calls, same embeddings as `original`.
    # Only built for English: in Vietnamese `original` already is this graph.
    "formula": dict(arch="router_gnn", graph="original_formula", model=dict(use_instance_norm=True), **_ORIGINAL_TRAIN),
    "formula_fixed": dict(
        arch="router_gnn", graph="original_formula", model=dict(use_instance_norm=True, fix_edge_order=True), **_ORIGINAL_TRAIN,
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
def _ragged(start: np.ndarray, count: np.ndarray) -> np.ndarray:
    """start[0], start[0]+1, ... (count[0] numbers), then the same for the next entry."""
    before = np.cumsum(count) - count
    return np.repeat(start - before, count) + np.arange(int(count.sum()))


class GraphBatch:
    """Blocks of joined graphs: question [blocks, g, x], agents [blocks, g*A, x], entities [blocks, most, x], one list of edges."""

    def __init__(self, **kw):
        self.__dict__.update(kw)


class GraphBank:
    NODE_TYPES = ("question", "entity", "agent")

    def __init__(self, graphs: Sequence, device, type_index: Optional[Dict[str, int]] = None):
        self.device, self.n, self.graphs = device, len(graphs), graphs
        self.agent_names = [str(a) for a in graphs[0].agent_names]
        if any([str(a) for a in g.agent_names] != self.agent_names for g in graphs):
            raise ValueError("All graphs of one bank must share the same agent list.")
        self.edge_types = sorted({et for g in graphs for et in g.edge_types})
        self.node_types = sorted({nt for g in graphs for nt in g.node_types})
        self.question = torch.cat([g["question"].x for g in graphs]).float().to(device)
        self.agent = torch.stack([g["agent"].x for g in graphs]).float().to(device)
        self.entity = torch.cat([g["entity"].x for g in graphs]).float().to(device)
        self.struct = None
        if all("struct_feat" in g["entity"] for g in graphs):
            self.struct = torch.cat([g["entity"].struct_feat for g in graphs]).float().to(device)
        self.entity_n = np.array([g["entity"].x.size(0) for g in graphs])
        self.entity_at = np.cumsum(self.entity_n) - self.entity_n

        # Edges as (type, source, target). Those that reach the question or an agent come first: the last layer needs no other.
        number = {et: i for i, et in enumerate(self.edge_types)}
        self.file_order = [[number[et] for et in g.edge_types if g[et].edge_index.numel()] for g in graphs]
        self.has = np.zeros((self.n, len(self.edge_types)), bool)
        parts, self.edge_n, self.edge_head = [], np.zeros(self.n, np.int64), np.zeros(self.n, np.int64)
        for i, g in enumerate(graphs):
            self.has[i, self.file_order[i]] = True
            for t in sorted(self.file_order[i], key=lambda t: self.edge_types[t][2] == "entity"):
                e = g[self.edge_types[t]].edge_index
                parts.append(torch.cat([torch.full((1, e.size(1)), t), e]))
                self.edge_n[i] += e.size(1)
                self.edge_head[i] += e.size(1) if self.edge_types[t][2] != "entity" else 0
        self.edge = torch.cat(parts, 1).to(device)
        self.edge_at = np.cumsum(self.edge_n) - self.edge_n
        side = {nt: i for i, nt in enumerate(self.NODE_TYPES)}
        self.ends = torch.tensor([[side[s] for s, _, _ in self.edge_types], [side[d] for _, _, d in self.edge_types]], device=device)
        ids = [(type_index or {}).get(str(getattr(g, "question_type", "") or "").strip().lower(), -1) for g in graphs]
        self.type_ids = torch.tensor(ids, dtype=torch.long, device=device)
        self._released = None

    @property
    def metadata(self):
        return self.node_types, self.edge_types

    @property
    def in_dim(self) -> int:
        return int(self.question.size(-1))

    def pick(self, ids: np.ndarray) -> GraphBatch:
        """ids [blocks, g]: the g graphs of a block become one graph, with their nodes in a row."""
        (blocks, g), ids = ids.shape, ids.reshape(-1)
        count = self.entity_n[ids].reshape(blocks, g)
        total, before = count.sum(1), np.cumsum(count, 1) - count
        most = int(total.max())
        ent = np.zeros(blocks * most, np.int64)             # unfilled places repeat row 0; no edge leads to them
        ent[_ragged(np.arange(blocks) * most, total)] = _ragged(self.entity_at[ids], count.reshape(-1))
        place = np.tile(np.arange(g), blocks)
        shift = np.stack([place, before.reshape(-1), place * len(self.agent_names)])
        near, far = self.edge_head[ids], self.edge_n[ids] - self.edge_head[ids]
        rows = np.stack([np.concatenate([_ragged(self.edge_at[ids], near), _ragged(self.edge_at[ids] + near, far)]),
                         np.concatenate([np.repeat(np.arange(len(ids)), near), np.repeat(np.arange(len(ids)), far)])])
        at, ent, shift, rows = (torch.from_numpy(x).to(self.device, non_blocking=True) for x in (ids, ent, shift, rows))
        kind, src, dst = self.edge[:, rows[0]]
        whole = lambda x, r: x.reshape(blocks, r, x.size(-1))
        return GraphBatch(n=blocks, most=most, question=whole(self.question[at], g), agent=whole(self.agent[at], g * len(self.agent_names)),
                          entity=whole(self.entity[ent], most), struct=None if self.struct is None else whole(self.struct[ent], most),
                          kind=kind, src=src + shift[self.ends[0][kind], rows[1]], dst=dst + shift[self.ends[1][kind], rows[1]],
                          slot=torch.div(rows[1], g, rounding_mode="floor"), near=int(near.sum()))

    def released_order(self) -> torch.Tensor:
        """
        [graphs, heads, edge types] -> number of the relation weight that the released code really applies.
        The library cuts the source rows with `index2ptr`, which needs sorted types. They are not, so the cuts are off.
        """
        if self._released is None:
            E = len(self.edge_types)
            table = np.tile(np.arange(HEADS * E).reshape(1, HEADS, E), (self.n, 1, 1))
            for i, order in enumerate(self.file_order):
                rows = {"question": 1, "agent": len(self.agent_names), "entity": int(self.entity_n[i])}
                parts = [(h, t, rows[self.edge_types[t][0]]) for h in range(HEADS) for t in order]
                types = torch.cat([torch.full((m,), h * E + t) for h, t, m in parts])
                cut = index2ptr(types, HEADS * E).tolist()              # on the CPU, as in HGTConv: a GPU cuts unsorted types differently
                at = 0
                for h, t, m in parts:
                    used = {max(w for w in range(HEADS * E) if cut[w] <= row < cut[w + 1]) for row in (at, at + m - 1)}
                    if len(used) != 1:
                        raise RuntimeError("one edge type got two relation weights")
                    table[i, h, t] = used.pop()
                    at += m
            self._released = torch.from_numpy(table).to(self.device)
        return self._released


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
# Loss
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


# --------------------------------------------------------------------------------------------------
# A group of routers of one kind, trained side by side
# --------------------------------------------------------------------------------------------------
class RouterGroup:
    """`fits` holds one (seed, train ids, validation ids) per router."""

    def __init__(self, spec: Dict[str, object], bank: GraphBank, table: "AnswerTable", agent_names: Sequence[str], dataset: str,
                 fits: Sequence[Tuple[int, Sequence[int], Sequence[int]]], costs: Optional[Dict[str, float]] = None,
                 epochs: Optional[int] = None, dropout: float = 0.2):
        self.spec, self.bank, self.table, self.names = spec, bank, table, list(agent_names)
        self.dev, self.epochs, self.m, self.dropout = bank.device, int(epochs or spec["epochs"]), len(fits), dropout
        self.training = False
        self.rng = [random.Random(seed) for seed, _, _ in fits]

        bbs = sorted({RouterGNN._norm(parse_backbone_role(a)[0]) for a in self.names})
        roles = sorted({RouterGNN._norm(parse_backbone_role(a)[1]) for a in self.names})
        self.bb_of = torch.tensor([bbs.index(RouterGNN._norm(parse_backbone_role(a)[0])) for a in self.names], device=self.dev)
        self.role_of = torch.tensor([roles.index(RouterGNN._norm(parse_backbone_role(a)[1])) for a in self.names], device=self.dev)
        self.n_bb = len(bbs)
        cfg = dict(spec["model"])
        struct = int(bank.struct.size(-1)) if cfg.pop("struct", False) and bank.struct is not None else 0
        shape = dict(in_dim=bank.in_dim, hid_dim=256, dropout=0.2, dataset_name=dataset, **cfg)
        if spec["arch"] == "query_mlp":
            shape.update(num_agents=len(self.names))
        else:
            shape.update(num_layers=2, metadata=bank.metadata, num_backbones=len(bbs), num_roles=len(roles),
                         bb_vocab=bbs, role_vocab=roles, struct_feat_dim=struct)
        nets = []
        for seed, _, _ in fits:                             # the released classes set the starting weights
            random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
            nets.append(build_router_model(str(spec["arch"]), **shape))
        self.net = nets[0]
        self._stack([dict(n.named_parameters()) for n in nets])
        self.opt = torch.optim.AdamW(self.rows, lr=float(spec["lr"]), weight_decay=1e-4, fused=self.dev.type == "cuda")
        self.sched = None
        if spec["cosine"] and self.epochs > 1:
            self.sched = torch.optim.lr_scheduler.CosineAnnealingLR(self.opt, T_max=self.epochs, eta_min=float(spec["lr"]) * 0.05)

        f1 = table.f1
        self.target = soft_targets(f1, float(spec["tau"]))
        spread = f1.max(1).values - f1.min(1).values
        self.weight = torch.where(spread < 1e-4, torch.zeros_like(spread), spread.clamp(min=0.25)) if spec["disagreement"] else torch.ones_like(spread)
        self.cost = torch.tensor(normalized_agent_cost_vector(self.names, costs), device=self.dev)
        # The released trainer skips questions on which every agent scores the same, unless another loss term uses them.
        use = self.weight.cpu().numpy() > 0
        self.train_ids = [[int(i) for i in train if use[i] or spec["type_ce"] or spec["cost"]] for _, train, _ in fits]
        self.val_ids = [list(val) for _, _, val in fits]

    # ---------------------------------------------------------------- weights
    def _stack(self, params: List[Dict[str, torch.nn.Parameter]]):
        """
        One long row of weights per router, with only those the model uses. The relation priors (`p_rel`) are kept apart,
        because the library leaves them out of an optimizer step when a graph has no edge of that type.
        """
        full = {k: torch.stack([p[k].detach() for p in params]).to(self.dev) for k in params[0]}
        prior = [k for k in full if ".p_rel." in k]
        self.prior = None
        if prior:
            types = self.net.convs[0].edge_types
            rows = [[full[f"convs.{li}.p_rel.{'__'.join(et)}"].view(self.m, HEADS) for et in types] for li in range(len(self.net.convs))]
            self.prior = torch.stack([torch.stack(r, 1) for r in rows], 1).requires_grad_()       # [routers, layers, types, heads]
            self.prior_state = [torch.zeros_like(self.prior), torch.zeros_like(self.prior), torch.zeros(*self.prior.shape[:3], 1, device=self.dev)]
        self.used, seen = [k for k in full if k not in prior], set()

        class Watch(dict):
            def __getitem__(self, k):
                seen.add(k)
                return dict.__getitem__(self, k)

        self.p = Watch(full)
        with torch.no_grad():
            self.forward(np.zeros((self.m, 1), np.int64))
        self.used = [k for k in self.used if k in seen]
        self.shapes = [full[k].shape for k in self.used]
        self.flat = torch.cat([full[k].reshape(self.m, -1) for k in self.used], 1).contiguous().requires_grad_()
        self.rows = [self.flat.data[j] for j in range(self.m)]
        self.p = None

    def _open(self):
        parts = self.flat.split([s[1:].numel() for s in self.shapes], 1)
        self.p = {k: x.view(s) for k, x, s in zip(self.used, parts, self.shapes)}

    def released(self, j: int) -> torch.nn.Module:
        """Router j as an instance of the released class."""
        state = dict(self.net.state_dict())
        with torch.no_grad():
            self._open()
            state.update({k: x[j].clone() for k, x in self.p.items()})
            if self.prior is not None:
                for li, conv in enumerate(self.net.convs):
                    for t, et in enumerate(conv.edge_types):
                        state[f"convs.{li}.p_rel.{'__'.join(et)}"] = self.prior[j, li, t].view(1, HEADS).clone()
        self.net.load_state_dict(state)
        return self.net.to(self.dev).eval()

    @torch.no_grad()
    def check(self, graphs: int = 4) -> float:
        """Largest difference between these scores and `model.forward` of the released class."""
        self.training, worst = False, 0.0
        picks = np.linspace(0, self.bank.n - 1, min(graphs, self.bank.n)).astype(np.int64)
        for j in sorted({0, self.m - 1}):
            net = self.released(j)
            for i in picks:
                g = self.bank.graphs[i].clone()
                for et in [et for et in g.edge_types if not g[et].edge_index.numel()]:
                    del g[et]
                self._open()
                mine = self.forward(np.full((self.m, 1), i))["logits"][j, 0]
                worst = max(worst, float((net(g.to(self.dev))["logits"] - mine).abs().max()))
        return worst

    # ---------------------------------------------------------------- layers, all with [routers, graphs per router, nodes, size]
    def _lin(self, name: str, x: torch.Tensor) -> torch.Tensor:
        w = self.p[name + ".weight"]
        y = torch.baddbmm(self.p[name + ".bias"].unsqueeze(1), x.reshape(self.m, -1, x.size(-1)), w.transpose(1, 2))
        return y.view(*x.shape[:-1], w.size(1))

    def _norm(self, name: str, x: torch.Tensor) -> torch.Tensor:
        one = [self.m] + [1] * (x.dim() - 2) + [-1]
        return F.layer_norm(x, x.shape[-1:]) * self.p[name + ".weight"].view(one) + self.p[name + ".bias"].view(one)

    def _drop(self, x: torch.Tensor) -> torch.Tensor:
        return F.dropout(x, self.dropout, self.training)

    def _scalar(self, name: str) -> torch.Tensor:
        return self.p[name].view(self.m, 1, 1)

    def _links(self, sizes: Dict[str, int], types, b, order=None):
        """Where each edge finds its source row (one row per edge type and source node) and its target node."""
        r, kinds = b.n // self.m, list(sizes)               # r blocks per router
        start = dict(zip(kinds, np.cumsum([0] + list(sizes.values()))[:-1]))
        starts = {k: [t for t, et in enumerate(types) if et[0] == k] for k in kinds}
        look, base = np.zeros((4, len(types)), np.int64), 0
        for k, ts in starts.items():
            for g, t in enumerate(ts):
                step = sizes[k] * (len(ts) if order is not None else 1)
                look[:, t] = (base + g * sizes[k] * (1 if order is not None else r), len(ts) * r * sizes[k], step, start[types[t][2]])
            base += self.m * r * len(ts) * sizes[k]
        first, per_router, per_graph, into = torch.from_numpy(look).to(self.dev, non_blocking=True)[:, b.kind]
        router = torch.div(b.slot, r, rounding_mode="floor")
        nodes = sum(sizes.values())
        return dict(sizes=sizes, starts={k: ts for k, ts in starts.items() if ts}, ends={et[2] for et in types}, nodes=nodes, r=r, order=order,
                    row=first + router * per_router + (b.slot - router * r) * per_graph + b.src, to=b.slot * nodes + into + b.dst,
                    router=router, kind=b.kind, near=b.near, types=len(types))

    def _hgt(self, li: int, x: Dict[str, torch.Tensor], ln: Dict[str, object], last: bool) -> Dict[str, Optional[torch.Tensor]]:
        """PyG's HGTConv for a group of routers."""
        m, r, H, D = self.m, ln["r"], HEADS, x["question"].size(-1)
        d, c = D // H, f"convs.{li}."
        kqv = {k: self._lin(f"{c}kqv_lin.lins.{k}", v) for k, v in x.items()}
        rel = torch.stack([self.p[c + "k_rel.weight"], self.p[c + "v_rel.weight"]], 2)              # [routers, heads*types, 2, d, d]
        rows = []
        for k, ts in ln["starts"].items():
            n, ts = ln["sizes"][k], torch.tensor(ts, device=self.dev)
            if ln["order"] is None:
                w, b, n = rel.view(m, H, ln["types"], 2, d, d)[:, :, ts], m, n * r
            else:
                who = torch.arange(m, device=self.dev).repeat_interleave(r).view(-1, 1, 1)
                w, b = rel[who, ln["order"][:, :, ts]], m * r
            z = kqv[k].reshape(b, n, 3, H, d).permute(0, 3, 2, 1, 4)[:, :, ::2]                      # keys and values
            rows.append((z.unsqueeze(2) @ w).permute(0, 2, 4, 3, 1, 5).reshape(-1, 2, H, d))
        cut = ln["near"] if last else ln["row"].numel()
        to = ln["to"][:cut]
        key, val = torch.cat(rows)[ln["row"][:cut]].unbind(1)
        q = torch.cat([v[..., D:2 * D] for v in kqv.values()], 2).reshape(-1, H, d)[to]
        a = (q * key).sum(-1) * self.prior[ln["router"][:cut], li, ln["kind"][:cut]] / math.sqrt(d)
        a = softmax(a, to, num_nodes=m * r * ln["nodes"])
        out = torch.zeros(m * r * ln["nodes"], D, device=self.dev).index_add_(0, to, (val * a.unsqueeze(-1)).flatten(1))
        out = out.view(m, r, ln["nodes"], D).split(list(ln["sizes"].values()), 2)
        new = {}
        for (k, v), o in zip(x.items(), out):
            if last and k == "entity":
                continue                                    # nothing reads the entities after the last layer
            new[k] = None
            if k in ln["ends"]:
                s = self.p[f"{c}skip.{k}"].sigmoid().view(m, 1, 1, 1)
                new[k] = s * self._lin(f"{c}out_lin.lins.{k}", F.gelu(o)) + (1 - s) * v
        return new

    def _convs(self, x, ln, residual: bool, norms: str):
        layers = len(self.net.convs)
        for li in range(layers):
            new = self._hgt(li, x, ln, li == layers - 1)
            if residual:
                x = {k: self._norm(f"{norms}.{li}.{k}", x[k] if v is None else x[k] + self._drop(v)) for k, v in new.items()}
            else:
                x = {k: self._drop(x[k] if v is None else v) for k, v in new.items()}
        return x["question"], x["agent"]

    def _factors(self, q: torch.Tensor) -> torch.Tensor:
        total = 0.0
        for part, ids in (("bb", self.bb_of), ("role", self.role_of)):
            e = self._lin(f"{part}_head_e", self.p[f"{part}_emb.weight"][:, ids]).unsqueeze(1)
            total = total + self._scalar(f"alpha_{part}") * self._lin(f"{part}_scorer", self._drop(torch.tanh(self._lin(f"{part}_head_q", q) * e))).squeeze(-1)
        return total

    def _scale(self, logits: torch.Tensor) -> torch.Tensor:
        return logits * torch.exp(self._scalar("log_logit_scale")).clamp(0.25, 6.0)

    def forward(self, ids: np.ndarray) -> Dict[str, Optional[torch.Tensor]]:
        """ids [routers, r] -> scores [routers, r, agents]."""
        (m, r), net, n_ag = ids.shape, self.net, len(self.names)
        at = torch.from_numpy(ids).to(self.dev, non_blocking=True)
        out = {"task_logits": None, "type_logits": None, "type_ids": self.bank.type_ids[at]}
        if isinstance(net, QueryMLPRouter):
            h = self.bank.question[at]
            for i in (0, 4):
                h = self._drop(F.gelu(self._norm(f"net.{i + 1}", self._lin(f"net.{i}", h))))
            h = self._lin("net.8", h)
            return dict(out, logits=self._scale(h) if net.learnable_temp else h)

        if isinstance(net, BipartiteGraphRouter):
            x = {"question": self._lin("lin_q", self.bank.question[at].unsqueeze(2)), "agent": self._lin("lin_a", self.bank.agent[at])}
            n = m * r
            slot = torch.arange(n, device=self.dev).repeat_interleave(n_ag).repeat(2)
            ag, zero = torch.arange(n_ag, device=self.dev).repeat(n), torch.zeros(n * n_ag, dtype=torch.long, device=self.dev)
            e = GraphBatch(n=n, slot=slot, kind=torch.cat([zero, zero + 1]), src=torch.cat([zero, ag]), dst=torch.cat([ag, zero]), near=2 * n * n_ag)
            q, a = self._convs(x, self._links({"question": 1, "agent": n_ag}, net.convs[0].edge_types, e), net.use_residual, "norms")
            logits = self._lin("scorer", self._drop(torch.tanh(self._lin("head_q", q) * self._lin("head_a", a)))).squeeze(-1)
            if net.factorized:
                logits = logits + self._factors(q)
            return dict(out, logits=self._scale(logits) if net.learnable_temp else logits)

        # The graphs of one router are joined into one block. With the released edge order each graph needs its own relation
        # weights, so there every graph is a block.
        order = None if net.fix_edge_order else self.bank.released_order()[at.reshape(-1)]
        b = self.bank.pick(ids if order is None else ids.reshape(-1, 1))
        side = lambda x: x.view(m, b.n // m, -1, x.size(-1))
        e = self._lin("lin_e", side(b.entity))
        if net.lin_e_struct is not None and b.struct is not None:
            e = e + self._lin("lin_e_struct.2", F.gelu(self._lin("lin_e_struct.0", side(b.struct))))
        x = {"question": self._lin("lin_q", side(b.question)), "entity": e, "agent": self._lin("lin_a", side(b.agent))}
        ln = self._links({k: v.size(2) for k, v in x.items()}, self.bank.edge_types, b, order)
        q, a = self._convs(x, ln, net.use_residual, "res_norms")
        q, a = q.reshape(m, r, 1, -1), a.reshape(m, r, n_ag, -1)
        ah = self._lin("head_a", a)
        logits = self._lin("scorer", self._drop(torch.tanh(self._lin("head_q", q) * ah))).squeeze(-1)
        if net.factorized:
            logits = logits + self._factors(q)
        q = q.squeeze(2)
        if net.online_type:
            out["type_logits"] = self._lin("task_head.2", F.gelu(self._lin("task_head.0", q)))
            kind = F.softmax(out["type_logits"], -1) @ self.p["type_emb.weight"]
        else:
            t = out["type_ids"]
            known = self.p["type_emb.weight"][torch.arange(m, device=self.dev).unsqueeze(1), t.clamp(min=0)]
            kind = torch.where((t >= 0).unsqueeze(-1), known, self._lin("type_proj", q))
        out["task_logits"] = self._lin("scorer_t", self._drop(torch.tanh(self._lin("head_t", kind).unsqueeze(2) * ah))).squeeze(-1)
        if net.online_type:
            logits = logits + self._scalar("gamma_task") * out["task_logits"]
        if net.learnable_temp:
            logits = self._scale(logits)
        elif net.use_instance_norm:
            logits = (logits - logits.mean(-1, keepdim=True)) / (logits.std(-1, unbiased=False, keepdim=True) + 1e-6)
        return dict(out, logits=logits)

    # ---------------------------------------------------------------- training
    def loss(self, ids: np.ndarray) -> torch.Tensor:
        """Sum over routers. An id of -1 is an empty place."""
        s = self.spec
        self._open()
        out = self.forward(np.maximum(ids, 0))
        at = torch.from_numpy(np.maximum(ids, 0)).to(self.dev, non_blocking=True)
        real = torch.from_numpy((ids >= 0).astype(np.float32)).to(self.dev, non_blocking=True)
        w, tgt, logits = self.weight[at], self.target[at], out["logits"]
        probs = torch.softmax(logits, -1)
        loss = _kl(logits, tgt, str(s["kl"]))
        if out["task_logits"] is not None:
            loss = loss + float(s["task_kl"]) * _kl(out["task_logits"], tgt, str(s["kl"]))
        loss = w * loss
        if s["type_ce"] and out["type_logits"] is not None:
            t = out["type_ids"]
            ce = F.cross_entropy(out["type_logits"].flatten(0, 1), t.clamp(min=0).flatten(), label_smoothing=0.05, reduction="none")
            loss = loss + float(s["type_ce"]) * ce.view_as(loss) * (t >= 0)
        if s["bb_entropy"]:
            mass = torch.zeros(*logits.shape[:2], self.n_bb, device=self.dev).index_add_(2, self.bb_of, probs)
            loss = loss - w * float(s["bb_entropy"]) * -(mass * (mass + 1e-9).log()).sum(-1)
        if s["cost"]:
            loss = loss + float(s["cost"]) * (probs * self.cost).sum(-1)
        return (loss * real).sum() / int(s["batch"])

    def step(self, ids: np.ndarray):
        """One optimizer step for every router that still has questions in this epoch."""
        self.loss(ids).backward()
        g, on = self.flat.grad, (ids >= 0).any(1)
        norm = torch.linalg.vector_norm(g, dim=1)
        if self.prior is not None:
            norm = torch.sqrt(norm ** 2 + self.prior.grad.square().sum((1, 2, 3)))
        scale = (1.0 / (norm + 1e-6)).clamp(max=1.0)
        g.mul_(scale.unsqueeze(1))
        for j, row in enumerate(self.rows):
            row.grad = g[j] if on[j] else None
        self.opt.step()
        if self.prior is not None:
            if isinstance(self.net, BipartiteGraphRouter):
                has = np.repeat(on[:, None], self.prior.size(2), 1)
            else:
                has = (self.bank.has[np.maximum(ids, 0)] & (ids >= 0)[..., None]).any(1)
            self._step_prior(self.prior.grad * scale.view(-1, 1, 1, 1), torch.from_numpy(has).to(self.dev, non_blocking=True))
            self.prior.grad = None
        self.flat.grad = None

    @torch.no_grad()
    def _step_prior(self, g: torch.Tensor, has: torch.Tensor):
        """AdamW as in torch, but only for the edge types that were present."""
        group = self.opt.param_groups[0]
        (b1, b2), lr, eps, decay = group["betas"], group["lr"], group["eps"], group["weight_decay"]
        m, v, t = self.prior_state
        has = has.view(has.size(0), 1, has.size(1), 1)
        t += has
        m.copy_(torch.where(has, b1 * m + (1 - b1) * g, m))
        v.copy_(torch.where(has, b2 * v + (1 - b2) * g * g, v))
        move = m / (1 - b1 ** t) / ((v / (1 - b2 ** t)).sqrt() + eps)
        self.prior.copy_(torch.where(has, self.prior * (1 - lr * decay) - lr * move, self.prior))

    def fit(self) -> List[Dict[str, object]]:
        bs = int(self.spec["batch"])
        best = [dict(best_epoch=0, best_val=-1.0, curve=[], questions=len(t)) for t in self.train_ids]
        keep, keep_prior, seconds = self.flat.detach().clone(), None if self.prior is None else self.prior.detach().clone(), []
        for ep in range(1, self.epochs + 1):
            t0 = time.time()
            self.training = True
            plan = np.full((self.m, math.ceil(max(map(len, self.train_ids)) / bs) * bs), -1, np.int64)
            for j, ids in enumerate(self.train_ids):
                self.rng[j].shuffle(ids)
                plan[j, :len(ids)] = ids
            for k in range(0, plan.shape[1], bs):
                self.step(plan[:, k:k + bs])
            if self.sched is not None:
                self.sched.step()
            for j, (score, probs) in enumerate(zip(self._scores(), best)):
                probs["curve"].append(round(score, 5))
                if score > probs["best_val"] + 1e-12:
                    probs.update(best_val=score, best_epoch=ep)
                    keep[j].copy_(self.flat.data[j])
                    if self.prior is not None:
                        keep_prior[j].copy_(self.prior.data[j])
            seconds.append(round(time.time() - t0, 2))
        self.flat.data.copy_(keep)
        if self.prior is not None:
            self.prior.data.copy_(keep_prior)
        self.epoch_seconds = seconds
        return [dict(b, best_val=round(b["best_val"], 5)) for b in best]

    def _scores(self) -> List[float]:
        """Validation score of every router."""
        out = []
        for probs, ids in zip(self.predict(self.val_ids), self.val_ids):
            at = torch.tensor(ids, device=self.dev)
            out.append((probs * self.table.f1[at]).sum(1).mean() if self.spec["val_metric"] == "expected_f1" else self.table.vote(probs, at).mean())
        return torch.stack(out).tolist()

    @torch.no_grad()
    def predict(self, ids: Sequence[Sequence[int]]) -> List[torch.Tensor]:
        """Agent weights for each router's own list of questions."""
        self.training, at_once = False, 16 if getattr(self.net, "fix_edge_order", True) else 4
        if not any(map(len, ids)):
            return [torch.zeros(0, len(self.names), device=self.dev) for _ in ids]
        self._open()
        plan = np.zeros((self.m, max(map(len, ids))), np.int64)
        for j, x in enumerate(ids):
            plan[j, :len(x)] = x
        out = torch.cat([torch.softmax(self.forward(plan[:, k:k + at_once])["logits"], -1) for k in range(0, plan.shape[1], at_once)], 1)
        return [out[j, :len(x)] for j, x in enumerate(ids)]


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
