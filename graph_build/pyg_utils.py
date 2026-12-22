# -*- coding: utf-8 -*-
import math
import re
import unicodedata
from collections import defaultdict, deque
from typing import Any, Dict, List, Set

import torch
from torch_geometric.data import HeteroData

from .utils import hash_vec, normalize_space

try:
    import regex as _uregex
except ImportError:
    _uregex = None

# 12-dim compact structural feature vector per entity/REL node:
# [0] log1p(mentions)/4.0
# [1] is_qhit (0/1)
# [2] is_rel (0/1)
# [3] log1p(degree)/4.0
# [4] inv_hop_dist = 1/(1+hop_dist) if reachable else 0.0
# [5..11] 7-class coarse NER type one-hot: PER, ORG, LOC, DATE/TIME, NUM/MONEY/PCT, TITLE/WORK, OTHER/REL
ENTITY_STRUCT_DIM = 12

_COARSE_TYPE_MAP = {
    "PERSON": 0, "PER": 0, "NORP": 0,
    "ORG": 1, "ORGANIZATION": 1, "FAC": 1,
    "LOC": 2, "GPE": 2, "LOCATION": 2,
    "DATE": 3, "TIME": 3,
    "CARDINAL": 4, "ORDINAL": 4, "QUANTITY": 4, "MONEY": 4, "PERCENT": 4, "NUM": 4,
    "TITLE": 5, "WORK_OF_ART": 5, "EVENT": 5, "LAW": 5, "PRODUCT": 5,
}


def _canon_unicode(s: str) -> str:
    s = unicodedata.normalize("NFC", normalize_space(str(s)).lower())
    if _uregex is not None:
        s = _uregex.sub(r"[^\p{L}\p{N}\s]", "", s)
    else:
        s = "".join(
            ch for ch in s
            if ch.isspace() or unicodedata.category(ch)[0] in ("L", "N")
        )
    return normalize_space(s)


def _agent_rich_text(a: Dict[str, Any]) -> str:
    parts = []
    if a.get("backbone_desc"):
        parts.append(str(a["backbone_desc"]))
    elif a.get("backbone_id"):
        parts.append(f"Backbone {a['backbone_id']}")
    if a.get("strategy"):
        parts.append(f"Strategy: {a['strategy']}")
    if a.get("role"):
        parts.append(f"Role: {a['role']}")
    if a.get("prompt"):
        parts.append(str(a["prompt"])[:360])
    return " | ".join(parts) if parts else str(a.get("id", ""))


def _entity_rich_text(e: Dict[str, Any]) -> str:
    eid = str(e.get("id", ""))
    etype = str(e.get("type", "ENT")).upper()
    if etype == "REL":
        clean_r = eid.replace("verb:", "").replace("dep:", "").replace("title:", "")
        return f"relation: {clean_r}"
    return f"{etype}: {eid}"


def embed_nodes(
    embedder,
    graph: Dict[str, Any],
    dim_hash: int = 64,
    embed_mode: str = "id_only",   # "id_only" (Baseline) | "rich" (H1 semantic features)
) -> Dict[str, torch.Tensor]:
    """
    Encode question, agents, and entities into node feature vectors.
    - `id_only` (default): preserves exact Baseline behavior.
    - `rich` (H1): encodes actual question text (query prefix for E5), agent backbone+strategy
      descriptions, and typed entity/relation text (passage prefix for E5).
    """
    ag_ids = [a["id"] for a in graph["agents"]]
    ent_ids = [e["id"] for e in graph["entities"]]
    keys = ["QUESTION::q"] + ag_ids + ent_ids

    if embed_mode != "rich":
        if embedder is not None:
            vecs = embedder.encode(keys, normalize_embeddings=True)
        else:
            vecs = [hash_vec(t, dim_hash) for t in keys]
        return {k: torch.tensor(v, dtype=torch.float) for k, v in zip(keys, vecs)}

    # Rich semantic mode (H1)
    q_text = normalize_space(graph.get("question", "") or "QUESTION::q")
    ag_texts = [_agent_rich_text(a) for a in graph["agents"]]
    ent_texts = [_entity_rich_text(e) for e in graph["entities"]]

    if embedder is not None:
        try:
            q_vec = embedder.encode([q_text], normalize_embeddings=True, role="query")
            p_vecs = embedder.encode(ag_texts + ent_texts, normalize_embeddings=True, role="passage")
        except TypeError:
            q_vec = embedder.encode([q_text], normalize_embeddings=True)
            p_vecs = embedder.encode(ag_texts + ent_texts, normalize_embeddings=True)
        out: Dict[str, torch.Tensor] = {"QUESTION::q": torch.tensor(q_vec[0], dtype=torch.float)}
        for k, v in zip(ag_ids + ent_ids, p_vecs):
            out[k] = torch.tensor(v, dtype=torch.float)
        return out

    all_texts = [q_text] + ag_texts + ent_texts
    return {k: torch.tensor(hash_vec(t, dim_hash), dtype=torch.float) for k, t in zip(keys, all_texts)}


def _compute_struct_feats(graph: Dict[str, Any], ent_ids: List[str]) -> torch.Tensor:
    """Compute [E, 12] structural metadata features for every entity/REL node directly from graph JSON."""
    E = len(ent_ids)
    if E == 0:
        return torch.zeros((0, ENTITY_STRUCT_DIM), dtype=torch.float)

    ent_objs = {e["id"]: e for e in graph.get("entities", [])}
    qhits: Set[str] = set(graph.get("question_linked_entities") or [])

    # Compute undirected degrees & shortest hop distance from qhits across entity-entity/REL edges
    adj: Dict[str, Set[str]] = defaultdict(set)
    ent_set = set(ent_ids)
    for ed in graph.get("edges", []):
        u, v, r = ed.get("source"), ed.get("target"), ed.get("rel")
        if r in ("q_ref", "support"):
            if u == "QUESTION::q" and v in ent_set:
                qhits.add(v)
            elif v == "QUESTION::q" and u in ent_set:
                qhits.add(u)
        elif u in ent_set and v in ent_set:
            adj[u].add(v)
            adj[v].add(u)

    hop_dist: Dict[str, int] = {}
    dq = deque()
    for qh in qhits:
        if qh in ent_set:
            hop_dist[qh] = 0
            dq.append(qh)
    while dq:
        cur = dq.popleft()
        d = hop_dist[cur]
        if d >= 8:
            continue
        for nb in adj.get(cur, ()):
            if nb not in hop_dist:
                hop_dist[nb] = d + 1
                dq.append(nb)

    feats = torch.zeros((E, ENTITY_STRUCT_DIM), dtype=torch.float)
    for i, eid in enumerate(ent_ids):
        e = ent_objs.get(eid, {})
        etype = str(e.get("type", "ENT")).upper()
        is_rel = 1.0 if etype == "REL" else 0.0
        mentions = max(0, int(e.get("mentions", 1)))
        is_qh = 1.0 if (eid in qhits or int(e.get("is_qhit", 0)) == 1) else 0.0
        deg = len(adj.get(eid, ()))
        # Since entity->REL->entity takes 2 raw hops, divide raw hop by 2.0 for semantic hop scale
        raw_h = hop_dist.get(eid, None)
        inv_hop = (1.0 / (1.0 + 0.5 * raw_h)) if raw_h is not None else 0.0

        feats[i, 0] = min(1.0, math.log1p(mentions) / 4.0)
        feats[i, 1] = is_qh
        feats[i, 2] = is_rel
        feats[i, 3] = min(1.0, math.log1p(deg) / 4.0)
        feats[i, 4] = inv_hop
        c_idx = _COARSE_TYPE_MAP.get(etype, 6)
        feats[i, 5 + c_idx] = 1.0
    return feats


def to_hetero(
    graph: Dict[str, Any],
    emb_map: Dict[str, torch.Tensor],
    include_struct_feat: bool = False,
    add_bidirectional_rel: bool = False,
) -> HeteroData:
    hetero = HeteroData()
    dim = next(iter(emb_map.values())).shape[0]

    hetero["question"].x = emb_map["QUESTION::q"].unsqueeze(0)

    agent_ids = [a["id"] for a in graph["agents"]]
    hetero["agent"].x = (
        torch.stack([emb_map[i] for i in agent_ids], dim=0)
        if agent_ids
        else torch.zeros((0, dim))
    )

    ent_ids = [e["id"] for e in graph["entities"]]
    hetero["entity"].x = (
        torch.stack([emb_map[i] for i in ent_ids], dim=0)
        if ent_ids
        else torch.zeros((0, dim))
    )
    if include_struct_feat:
        hetero["entity"].struct_feat = _compute_struct_feats(graph, ent_ids)

    ent_map = {nid: i for i, nid in enumerate(ent_ids)}
    agent_map = {nid: i for i, nid in enumerate(agent_ids)}

    buckets = defaultdict(lambda: ([], []))
    trainable_masks = defaultdict(list)
    seen_e_edges = set()

    def B(st, rel, dt, s, d, trainable: bool):
        key = (st, rel, dt, s, d)
        if key in seen_e_edges:
            return
        seen_e_edges.add(key)
        buckets[(st, rel, dt)][0].append(s)
        buckets[(st, rel, dt)][1].append(d)
        trainable_masks[(st, rel, dt)].append(1 if trainable else 0)

    for ed in graph["edges"]:
        a, b, rel = ed["source"], ed["target"], ed["rel"]
        frozen = bool(ed.get("frozen", True))
        trainable = not frozen
        if a == "QUESTION::q" and b in ent_map and rel in ("q_ref", "support"):
            B("question", rel, "entity", 0, ent_map[b], trainable)
        elif a in ent_map and b == "QUESTION::q" and rel in ("q_ref", "support"):
            B("entity", rel, "question", ent_map[a], 0, trainable)
        elif a in agent_map and b in ent_map and rel == "manages":
            B("agent", "manages", "entity", agent_map[a], ent_map[b], trainable)
        elif a in ent_map and b in agent_map and rel == "managed_by":
            B("entity", "managed_by", "agent", ent_map[a], agent_map[b], trainable)
        elif a in ent_map and b in ent_map:
            B("entity", rel, "entity", ent_map[a], ent_map[b], trainable)
            if add_bidirectional_rel:
                if rel == "inc:src":
                    B("entity", "inc:src_rev", "entity", ent_map[b], ent_map[a], trainable)
                elif rel == "inc:tgt":
                    B("entity", "inc:tgt_rev", "entity", ent_map[b], ent_map[a], trainable)
        elif a == "QUESTION::q" and b in agent_map and rel == "q2agent":
            B("question", "q2agent", "agent", 0, agent_map[b], trainable)
        elif a in agent_map and b == "QUESTION::q" and rel == "q2agent_rev":
            B("agent", "q2agent_rev", "question", agent_map[a], 0, trainable)

    for (stype, rel, dtype), (s_list, d_list) in buckets.items():
        hetero[(stype, rel, dtype)].edge_index = torch.tensor([s_list, d_list], dtype=torch.long)
        hetero[(stype, rel, dtype)].trainable_mask = torch.tensor(
            trainable_masks[(stype, rel, dtype)], dtype=torch.uint8
        )

    pos_set = {e["id"] for e in graph["entities"] if e.get("is_positive", 0) == 1}
    hetero["entity"].pos_mask = torch.tensor(
        [1 if eid in pos_set else 0 for eid in ent_ids], dtype=torch.uint8
    )

    answer = graph.get("answer", None)
    ans_mask = [0] * len(ent_ids)
    if isinstance(answer, str) and answer.strip():
        cand = {_canon_unicode(answer)}
        v2 = _canon_unicode(answer.split("(")[0]) if "(" in answer else ""
        if v2:
            cand.add(v2)
        v3 = _canon_unicode(answer.split(",")[0]) if "," in answer else ""
        if v3:
            cand.add(v3)

        norm2idx = {}
        for i, name in enumerate(ent_ids):
            variants = [name, name.split("(")[0], name.split(",")[0]]
            for v in variants:
                key = _canon_unicode(v)
                if key and key not in norm2idx:
                    norm2idx[key] = i

        found = set(i for k in cand if k in norm2idx for i in [norm2idx[k]])
        if not found:
            ent_canon = [_canon_unicode(n) for n in ent_ids]
            for i, en in enumerate(ent_canon):
                if any((k and (k in en or en in k)) for k in cand):
                    found.add(i)

        if not found and cand:
            toks_ans = set(next(iter(cand)).split())
            best_i, best = -1, 0.0
            ent_canon = [_canon_unicode(n) for n in ent_ids]
            for i, en in enumerate(ent_canon):
                toks_en = set(en.split())
                if not toks_en:
                    continue
                inter = len(toks_ans & toks_en)
                union = len(toks_ans | toks_en)
                score = inter / union if union else 0.0
                if score > best:
                    best, best_i = score, i
            if best >= 0.6 and best_i >= 0:
                found.add(best_i)

        for i in found:
            ans_mask[i] = 1

    hetero["entity"].answer_mask = torch.tensor(ans_mask, dtype=torch.uint8)
    hetero.agent_names = agent_ids
    hetero.entity_names = ent_ids
    hetero.sample_id = graph.get("meta", {}).get("id")
    hetero.question_text = graph.get("question")
    hetero.answer_text = graph.get("answer")
    return hetero
