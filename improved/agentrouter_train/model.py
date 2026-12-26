# -*- coding: utf-8 -*-
"""
Phase 2 Router Architectures (100% backward-compatible with Baseline RouterGNN):
  1. RouterGNN:
       - Baseline mode (default flags): exact original HGTConv + q⊙a scoring
       - Upgraded mode (Phase 2):
           * Entity structural feature fusion (NER type, mentions, is_qhit, degree, hop dist)
           * Residual + LayerNorm around HGTConv layers
           * Factorized Backbone × Strategy scoring (s_joint + α_b*s_bb + α_r*s_role)
           * Online Question-Type Auxiliary Head (supervised at train, soft predicted & fused at inference -> 0 oracle dependency)
           * Learnable logit temperature (replaces forced z-score norm)
  2. QueryMLPRouter (H8 Learned Baseline #1): query embedding -> MLP -> 24 logits (no KG)
  3. BipartiteGraphRouter (H8 Learned Baseline #2): HGTConv over question<->agent only (no Entity/REL nodes)
"""

import json
import os
import re
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import HeteroData
from torch_geometric.nn import HGTConv, Linear


class RouterGNN(nn.Module):
    DEFAULT_BB_VOCAB = ["gemma2_2b", "llama3p2_3b", "phi3p5_mini", "qwen2p5_3b"]  # 4
    DEFAULT_ROLE_VOCAB = ["cot", "mad", "raw", "react_reflect", "sc", "summary"]  # 6

    DEFAULT_TYPE_VOCAB = [
        "comparison::Location", "comparison::Time", "comparison::Boolean", "comparison::Person", "comparison::Relation",
        "inference::Location", "inference::Time", "inference::Boolean", "inference::Person", "inference::Relation",
        "compositional::Location", "compositional::Time", "compositional::Boolean", "compositional::Person", "compositional::Relation",
        "bridge_comparison::Location", "bridge_comparison::Time", "bridge_comparison::Boolean", "bridge_comparison::Person", "bridge_comparison::Relation",
    ]

    def __init__(
        self,
        in_dim: int,
        hid_dim: int,
        num_layers: int,
        metadata,
        dropout: float = 0.2,
        num_backbones: int = 4,
        num_roles: int = 6,
        id_residual_weight: float = 0.5,
        bb_vocab: Optional[List[str]] = None,
        role_vocab: Optional[List[str]] = None,
        logit_noise_std: float = 0.0,
        type_vocab: Optional[List[str]] = None,
        use_instance_norm: bool = False,
        type_label_smoothing: float = 0.05,
        dataset_name: Optional[str] = None,
        type_vocab_path: Optional[str] = None,
        # ---- Phase 2 Upgrade Flags (all default False/0 -> exact Baseline compatibility) ----
        struct_feat_dim: int = 0,
        factorized: bool = False,
        online_type: bool = False,
        learnable_temp: bool = False,
        use_residual: bool = False,
        fix_edge_order: bool = False,
    ):
        super().__init__()

        # HGTConv only applies the right relation weights when edge types arrive in the order of `metadata`.
        # The released code passes them in the order of each graph file. False keeps that behaviour.
        self.fix_edge_order = bool(fix_edge_order)
        self.edge_type_order = [tuple(et) for et in metadata[1]]
        self.in_dim = int(in_dim)
        self.hid_dim = int(hid_dim)
        self.num_layers = int(num_layers)
        self.num_backbones = int(num_backbones)
        self.num_roles = int(num_roles)
        self.num_agents = self.num_backbones * self.num_roles
        self.logit_noise_std = float(logit_noise_std)
        self.use_instance_norm = bool(use_instance_norm)
        self.type_label_smoothing = float(type_label_smoothing)

        # Phase 2 flags
        self.struct_feat_dim = int(struct_feat_dim)
        self.factorized = bool(factorized)
        self.online_type = bool(online_type)
        self.learnable_temp = bool(learnable_temp)
        self.use_residual = bool(use_residual)

        # Backbones/roles
        bb_vocab = list(bb_vocab) if bb_vocab is not None else list(self.DEFAULT_BB_VOCAB)
        role_vocab = list(role_vocab) if role_vocab is not None else list(self.DEFAULT_ROLE_VOCAB)
        if len(bb_vocab) != self.num_backbones or len(role_vocab) != self.num_roles:
            raise ValueError(
                f"bb_vocab/role_vocab sizes must be {self.num_backbones}/{self.num_roles}, "
                f"got {len(bb_vocab)}/{len(role_vocab)}."
            )
        self._bb_vocab_list = [self._norm(x) for x in bb_vocab]
        self._role_vocab_list = [self._norm(x) for x in role_vocab]
        self._bb2id = {b: i for i, b in enumerate(self._bb_vocab_list)}
        self._role2id = {r: i for i, r in enumerate(self._role_vocab_list)}

        # Type vocab
        if type_vocab is not None:
            _type_vocab_list = list(type_vocab)
        elif dataset_name is not None:
            _type_vocab_list = self._load_type_vocab_from_dataset(dataset_name, type_vocab_path)
        else:
            _type_vocab_list = list(self.DEFAULT_TYPE_VOCAB)

        _type_vocab_list = self._dedup_preserve_order([self._norm_type_name(t) for t in _type_vocab_list])
        if len(_type_vocab_list) == 0:
            _type_vocab_list = list(self.DEFAULT_TYPE_VOCAB)

        self._type_vocab_list = _type_vocab_list
        self._type_vocab_norm = [self._norm_type_name(t) for t in self._type_vocab_list]
        self._type_index = {t: i for i, t in enumerate(self._type_vocab_norm)}
        self.num_tasks = len(self._type_vocab_list)

        # Projections
        self.lin_q = Linear(in_dim, hid_dim)
        self.lin_e = Linear(in_dim, hid_dim)
        self.lin_a = Linear(in_dim, hid_dim)

        # Optional entity structural metadata projection (H1)
        if self.struct_feat_dim > 0:
            self.lin_e_struct = nn.Sequential(
                nn.Linear(self.struct_feat_dim, hid_dim),
                nn.GELU(),
                nn.Linear(hid_dim, hid_dim),
            )
        else:
            self.lin_e_struct = None

        # HGT blocks
        self.convs = nn.ModuleList([
            HGTConv(in_channels=hid_dim, out_channels=hid_dim, metadata=metadata, heads=2)
            for _ in range(num_layers)
        ])
        if self.use_residual:
            self.res_norms = nn.ModuleList([
                nn.ModuleDict({nt: nn.LayerNorm(hid_dim) for nt in ("question", "entity", "agent")})
                for _ in range(num_layers)
            ])
        else:
            self.res_norms = None

        # Backbone / Role embeddings & legacy placeholders (active when factorized=True)
        self.bb_emb = nn.Embedding(self.num_backbones, hid_dim)
        self.role_emb = nn.Embedding(self.num_roles, hid_dim)
        self.agent_fuse = nn.Sequential(nn.Linear(hid_dim * 3, hid_dim), nn.ReLU(), nn.Linear(hid_dim, hid_dim))
        self.film_gamma = nn.Linear(hid_dim, hid_dim)
        self.film_beta = nn.Linear(hid_dim, hid_dim)
        self.role_bias = nn.Embedding(self.num_roles, 1)
        self.agent_bias = nn.Embedding(self.num_agents, 1)
        nn.init.zeros_(self.agent_bias.weight)
        nn.init.zeros_(self.role_bias.weight)
        self.id_residual_weight = nn.Parameter(torch.tensor(float(id_residual_weight)))
        self.bb_center_alpha = nn.Parameter(torch.tensor(0.30))
        self.role_center_alpha = nn.Parameter(torch.tensor(0.30))
        self.bb_gate_head = nn.Sequential(nn.Linear(hid_dim, hid_dim), nn.ReLU(), nn.Linear(hid_dim, self.num_backbones))
        self.role_gate_head = nn.Sequential(nn.Linear(hid_dim, hid_dim), nn.ReLU(), nn.Linear(hid_dim, self.num_roles))
        self.ln_agent = nn.LayerNorm(hid_dim)

        # Factorized Backbone & Role scoring branches (H2)
        if self.factorized:
            self.bb_head_q = nn.Linear(hid_dim, hid_dim)
            self.bb_head_e = nn.Linear(hid_dim, hid_dim)
            self.bb_scorer = nn.Linear(hid_dim, 1)
            self.role_head_q = nn.Linear(hid_dim, hid_dim)
            self.role_head_e = nn.Linear(hid_dim, hid_dim)
            self.role_scorer = nn.Linear(hid_dim, 1)
            self.alpha_bb = nn.Parameter(torch.tensor(0.5))
            self.alpha_role = nn.Parameter(torch.tensor(0.5))

        # Main routing head (q ⊙ a)
        self.dropout = nn.Dropout(p=dropout)
        self.head_q = nn.Linear(hid_dim, hid_dim)
        self.head_a = nn.Linear(hid_dim, hid_dim)
        self.scorer = nn.Linear(hid_dim, 1)

        # Task routing head (t ⊙ a) & Online Question-Type classifier (`task_head`)
        self.type_emb = nn.Embedding(self.num_tasks, hid_dim)
        self.type_proj = nn.Linear(hid_dim, hid_dim)
        self.head_t = nn.Linear(hid_dim, hid_dim)
        self.scorer_t = nn.Linear(hid_dim, 1)
        self.task_head = nn.Sequential(nn.Linear(hid_dim, hid_dim), nn.GELU(), nn.Linear(hid_dim, self.num_tasks))

        if self.online_type:
            self.gamma_task = nn.Parameter(torch.tensor(0.35))

        if self.learnable_temp:
            self.log_logit_scale = nn.Parameter(torch.tensor(0.0))

        # Legacy skill params
        self._agent_task_skill_raw = nn.Parameter(torch.zeros(self.num_agents, self.num_tasks))
        self._bb_task_skill_raw = nn.Parameter(torch.zeros(self.num_backbones, self.num_tasks))
        nn.init.normal_(self._agent_task_skill_raw, mean=0.0, std=0.02)
        nn.init.normal_(self._bb_task_skill_raw, mean=0.0, std=0.02)
        self.softplus = nn.Softplus()
        self._convs_on_cpu = False

    # ---------------- utils ----------------
    @staticmethod
    def _norm(s: str) -> str:
        s = (s or "").strip().lower()
        s = re.sub(r"[\s\-]+", "_", s)
        return s

    @staticmethod
    def _norm_type_name(s: str) -> str:
        return (s or "").strip().lower()

    @staticmethod
    def _dedup_preserve_order(items):
        seen, out = set(), []
        for x in items:
            if x not in seen:
                seen.add(x)
                out.append(x)
        return out

    def _load_type_vocab_from_dataset(self, dataset_name: str, path_override: Optional[str] = None) -> List[str]:
        ds = (dataset_name or "").strip()
        if not ds:
            return list(self.DEFAULT_TYPE_VOCAB)
        # Support multi-dataset names like "hotpotqa+newsqa" -> union of type vocabs
        if "+" in ds or "," in ds:
            parts = [p.strip() for p in re.split(r"[+,]", ds) if p.strip()]
            merged = []
            for p in parts:
                merged.extend(self._load_type_vocab_from_dataset(p, None))
            return self._dedup_preserve_order(merged) or list(self.DEFAULT_TYPE_VOCAB)

        path = path_override or os.path.join("prompts", f"{ds}.json")
        try:
            with open(path, "r", encoding="utf-8") as f:
                obj = json.load(f)
        except Exception:
            return list(self.DEFAULT_TYPE_VOCAB)

        if isinstance(obj, list) and all(isinstance(x, str) for x in obj):
            return obj
        if isinstance(obj, dict):
            for key in ("type_vocab", "types", "labels"):
                val = obj.get(key, None)
                if isinstance(val, list) and all(isinstance(x, str) for x in val):
                    return val
        return list(self.DEFAULT_TYPE_VOCAB)

    def _parse_agent_ids(self, agent_names: Optional[List[str]], A: int, dev) -> Tuple[torch.Tensor, torch.Tensor]:
        bb_ids, role_ids = [], []
        if agent_names and len(agent_names) == A:
            for name in agent_names:
                m = re.match(r"^backbone::(.+?)::agent::(.+)$", self._norm(str(name)))
                if m:
                    bb = self._norm(m.group(1))
                    ro = self._norm(m.group(2))
                    bb_ids.append(self._bb2id.get(bb, 0))
                    role_ids.append(self._role2id.get(ro, 0))
                else:
                    bb_ids.append(0)
                    role_ids.append(0)
        else:
            for i in range(A):
                bb_ids.append((i // max(self.num_roles, 1)) % self.num_backbones)
                role_ids.append(i % self.num_roles)
        return (
            torch.tensor(bb_ids, dtype=torch.long, device=dev),
            torch.tensor(role_ids, dtype=torch.long, device=dev),
        )

    def _apply_dropout_dict(self, x_dict):
        return {k: self.dropout(v) for k, v in x_dict.items()}

    def _run_convs(self, x_dict, edge_index_dict, device_str: str):
        if self.fix_edge_order:
            edge_index_dict = {et: edge_index_dict[et] for et in self.edge_type_order if et in edge_index_dict}
        out = x_dict
        for li, conv in enumerate(self.convs):
            prev = out
            nxt = conv(out, edge_index_dict)
            if self.use_residual and self.res_norms is not None:
                merged = {}
                for k, v in prev.items():
                    nv = nxt.get(k, None)
                    if nv is not None and nv.shape == v.shape:
                        nv = self.dropout(nv)
                        merged[k] = self.res_norms[li][k](v + nv)
                    else:
                        merged[k] = self.res_norms[li][k](v)
                out = merged
            else:
                # Preserve any node type dropped by conv (e.g. isolated nodes)
                merged = {}
                for k, v in prev.items():
                    nv = nxt.get(k, None)
                    merged[k] = self.dropout(nv) if (nv is not None and nv.shape == v.shape) else self.dropout(v)
                out = merged
        return out

    # ---------------- forward ----------------
    def forward(self, data: HeteroData):
        dev = data["question"].x.device
        device_str = dev.type

        e_feat = self.lin_e(data["entity"].x)
        if self.lin_e_struct is not None:
            sf = getattr(data["entity"], "struct_feat", None)
            if sf is not None and sf.size(0) == e_feat.size(0) and sf.size(-1) == self.struct_feat_dim:
                e_feat = e_feat + self.lin_e_struct(sf.to(dev))

        x_dict = {
            "question": self.lin_q(data["question"].x),
            "entity": e_feat,
            "agent": self.lin_a(data["agent"].x),
        }
        x_dict = self._run_convs(x_dict, data.edge_index_dict, device_str=device_str)

        q = x_dict["question"]  # [1, H]
        a = x_dict["agent"]     # [A, H]
        A = a.size(0)

        # Main joint routing score: q ⊙ a
        qh = self.head_q(q).expand_as(a)
        ah = self.head_a(a)
        h = self.dropout(torch.tanh(qh * ah))
        logits = self.scorer(h).squeeze(-1)  # [A]

        # Factorized Backbone × Strategy additive scores (H2)
        if self.factorized:
            ag_names = getattr(data, "agent_names", None)
            bb_ids, role_ids = self._parse_agent_ids(ag_names, A, dev)
            bb_v = self.bb_emb(bb_ids)       # [A, H]
            ro_v = self.role_emb(role_ids)   # [A, H]

            h_bb = self.dropout(torch.tanh(self.bb_head_q(q).expand_as(bb_v) * self.bb_head_e(bb_v)))
            s_bb = self.bb_scorer(h_bb).squeeze(-1)

            h_ro = self.dropout(torch.tanh(self.role_head_q(q).expand_as(ro_v) * self.role_head_e(ro_v)))
            s_ro = self.role_scorer(h_ro).squeeze(-1)

            logits = logits + self.alpha_bb * s_bb + self.alpha_role * s_ro

        # Question type ID (ground truth when present on train split)
        raw_type = getattr(data, "question_type", None)
        type_id = None
        if isinstance(raw_type, str) and raw_type.strip():
            key = self._norm_type_name(raw_type)
            type_id = self._type_index.get(key, None)

        type_pred_logits = self.task_head(q.squeeze(0))  # [num_tasks]

        if self.online_type:
            # Online soft type embedding: ZERO dependency on oracle question_type at inference!
            p_qtype = F.softmax(type_pred_logits, dim=-1)  # [num_tasks]
            t_vec = torch.matmul(p_qtype, self.type_emb.weight)  # [H]
            th = self.head_t(t_vec).unsqueeze(0).expand_as(ah)
            ht = self.dropout(torch.tanh(th * ah))
            task_logits = self.scorer_t(ht).squeeze(-1)
            p_task = F.softmax(task_logits, dim=-1)
            # Fuse online task routing into main logits
            logits = logits + self.gamma_task * task_logits
        else:
            if type_id is not None:
                t_vec = self.type_emb(torch.tensor([type_id], device=dev)).squeeze(0)
            else:
                t_vec = self.type_proj(q.squeeze(0))
            th = self.head_t(t_vec).unsqueeze(0).expand_as(ah)
            ht = self.dropout(torch.tanh(th * ah))
            task_logits = self.scorer_t(ht).squeeze(-1)
            p_task = F.softmax(task_logits, dim=-1)

        # Logit calibration: Learnable temperature (H2) vs legacy forced z-norm (Baseline)
        if self.learnable_temp:
            scale = torch.exp(self.log_logit_scale).clamp(0.25, 6.0)
            logits = logits * scale
        elif self.use_instance_norm:
            mu = logits.mean()
            sigma = logits.std(unbiased=False) + 1e-6
            logits = (logits - mu) / sigma

        if self.training and self.logit_noise_std > 0.0:
            logits = logits + torch.randn_like(logits) * self.logit_noise_std

        g_bb = torch.zeros(self.num_backbones, device=dev)
        g_ro = torch.zeros(self.num_roles, device=dev)

        return {
            "logits": logits,
            "task_logits": task_logits,
            "p_task": p_task,
            "type_pred_logits": type_pred_logits,
            "gate_bb": g_bb,
            "gate_role": g_ro,
            "type_id": int(type_id) if type_id is not None else None,
        }


class QueryMLPRouter(nn.Module):
    """
    H8 Learned Baseline #1: Query-Only MLP Router (NO Knowledge Graph, NO entity/agent nodes).
    Maps question embedding directly to 24 agent logits.
    """

    def __init__(
        self,
        in_dim: int,
        hid_dim: int = 256,
        num_agents: int = 24,
        dropout: float = 0.2,
        dataset_name: Optional[str] = None,
        learnable_temp: bool = True,
        **kwargs,
    ):
        super().__init__()
        self.num_agents = int(num_agents)
        self.learnable_temp = bool(learnable_temp)
        self.net = nn.Sequential(
            nn.Linear(in_dim, hid_dim),
            nn.LayerNorm(hid_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hid_dim, hid_dim),
            nn.LayerNorm(hid_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hid_dim, self.num_agents),
        )
        if self.learnable_temp:
            self.log_logit_scale = nn.Parameter(torch.tensor(0.0))

    def forward(self, data: HeteroData):
        qx = data["question"].x.squeeze(0)  # [in_dim]
        logits = self.net(qx)               # [A]
        if self.learnable_temp:
            logits = logits * torch.exp(self.log_logit_scale).clamp(0.25, 6.0)
        return {
            "logits": logits,
            "task_logits": None,
            "p_task": None,
            "type_pred_logits": None,
            "type_id": None,
        }


class BipartiteGraphRouter(nn.Module):
    """
    H8 Learned Baseline #2: Simplified GraphRouter (Bipartite Question <-> Agent graph ONLY).
    Completely removes all Entity and REL nodes & edges to isolate the true value of the Entity KG.
    """

    def __init__(
        self,
        in_dim: int,
        hid_dim: int = 256,
        num_layers: int = 2,
        dropout: float = 0.2,
        num_backbones: int = 4,
        num_roles: int = 6,
        bb_vocab: Optional[List[str]] = None,
        role_vocab: Optional[List[str]] = None,
        dataset_name: Optional[str] = None,
        factorized: bool = True,
        learnable_temp: bool = True,
        use_residual: bool = True,
        **kwargs,
    ):
        super().__init__()
        bipartite_meta = (
            ["question", "agent"],
            [("question", "q2agent", "agent"), ("agent", "q2agent_rev", "question")],
        )
        self.num_backbones = int(num_backbones)
        self.num_roles = int(num_roles)
        self.factorized = bool(factorized)
        self.learnable_temp = bool(learnable_temp)
        self.use_residual = bool(use_residual)

        bb_vocab = list(bb_vocab) if bb_vocab is not None else list(RouterGNN.DEFAULT_BB_VOCAB)
        role_vocab = list(role_vocab) if role_vocab is not None else list(RouterGNN.DEFAULT_ROLE_VOCAB)
        self._bb2id = {RouterGNN._norm(b): i for i, b in enumerate(bb_vocab)}
        self._role2id = {RouterGNN._norm(r): i for i, r in enumerate(role_vocab)}

        self.lin_q = Linear(in_dim, hid_dim)
        self.lin_a = Linear(in_dim, hid_dim)
        self.convs = nn.ModuleList([
            HGTConv(in_channels=hid_dim, out_channels=hid_dim, metadata=bipartite_meta, heads=2)
            for _ in range(num_layers)
        ])
        self.norms = nn.ModuleList([
            nn.ModuleDict({"question": nn.LayerNorm(hid_dim), "agent": nn.LayerNorm(hid_dim)})
            for _ in range(num_layers)
        ])
        self.dropout = nn.Dropout(p=dropout)
        self.head_q = nn.Linear(hid_dim, hid_dim)
        self.head_a = nn.Linear(hid_dim, hid_dim)
        self.scorer = nn.Linear(hid_dim, 1)

        if self.factorized:
            self.bb_emb = nn.Embedding(self.num_backbones, hid_dim)
            self.role_emb = nn.Embedding(self.num_roles, hid_dim)
            self.bb_head_q = nn.Linear(hid_dim, hid_dim)
            self.bb_head_e = nn.Linear(hid_dim, hid_dim)
            self.bb_scorer = nn.Linear(hid_dim, 1)
            self.role_head_q = nn.Linear(hid_dim, hid_dim)
            self.role_head_e = nn.Linear(hid_dim, hid_dim)
            self.role_scorer = nn.Linear(hid_dim, 1)
            self.alpha_bb = nn.Parameter(torch.tensor(0.5))
            self.alpha_role = nn.Parameter(torch.tensor(0.5))

        if self.learnable_temp:
            self.log_logit_scale = nn.Parameter(torch.tensor(0.0))

    def forward(self, data: HeteroData):
        dev = data["question"].x.device
        A = data["agent"].x.size(0)
        x_dict = {
            "question": self.lin_q(data["question"].x),
            "agent": self.lin_a(data["agent"].x),
        }
        # Construct clean bipartite edges only (ignore all entity edges)
        idx_a = torch.arange(A, device=dev, dtype=torch.long)
        idx_q = torch.zeros(A, device=dev, dtype=torch.long)
        ei_dict = {
            ("question", "q2agent", "agent"): torch.stack([idx_q, idx_a], dim=0),
            ("agent", "q2agent_rev", "question"): torch.stack([idx_a, idx_q], dim=0),
        }

        out = x_dict
        for li, conv in enumerate(self.convs):
            nxt = conv(out, ei_dict)
            if self.use_residual:
                out = {k: self.norms[li][k](out[k] + self.dropout(nxt[k])) for k in out}
            else:
                out = {k: self.dropout(nxt[k]) for k in out}

        q, a = out["question"], out["agent"]
        h = self.dropout(torch.tanh(self.head_q(q).expand_as(a) * self.head_a(a)))
        logits = self.scorer(h).squeeze(-1)

        if self.factorized:
            ag_names = getattr(data, "agent_names", None)
            bb_ids, role_ids = [], []
            if ag_names and len(ag_names) == A:
                for nm in ag_names:
                    m = re.match(r"^backbone::(.+?)::agent::(.+)$", RouterGNN._norm(str(nm)))
                    bb_ids.append(self._bb2id.get(RouterGNN._norm(m.group(1)), 0) if m else 0)
                    role_ids.append(self._role2id.get(RouterGNN._norm(m.group(2)), 0) if m else 0)
            else:
                for i in range(A):
                    bb_ids.append((i // max(self.num_roles, 1)) % self.num_backbones)
                    role_ids.append(i % self.num_roles)
            bb_t = torch.tensor(bb_ids, dtype=torch.long, device=dev)
            ro_t = torch.tensor(role_ids, dtype=torch.long, device=dev)
            s_bb = self.bb_scorer(self.dropout(torch.tanh(self.bb_head_q(q).expand_as(a) * self.bb_head_e(self.bb_emb(bb_t))))).squeeze(-1)
            s_ro = self.role_scorer(self.dropout(torch.tanh(self.role_head_q(q).expand_as(a) * self.role_head_e(self.role_emb(ro_t))))).squeeze(-1)
            logits = logits + self.alpha_bb * s_bb + self.alpha_role * s_ro

        if self.learnable_temp:
            logits = logits * torch.exp(self.log_logit_scale).clamp(0.25, 6.0)

        return {
            "logits": logits,
            "task_logits": None,
            "p_task": None,
            "type_pred_logits": None,
            "type_id": None,
        }


def build_router_model(arch: str, **kwargs) -> nn.Module:
    a = (arch or "router_gnn").strip().lower()
    if a == "query_mlp":
        return QueryMLPRouter(**kwargs)
    if a == "bipartite_gnn":
        return BipartiteGraphRouter(**kwargs)
    return RouterGNN(**kwargs)
