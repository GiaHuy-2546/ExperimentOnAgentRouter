# -*- coding: utf-8 -*-
"""
Track #3 — Phase 1: Capability / Motif Abstraction Layer.

Lifts agent competence edges from raw surface entities (e.g., "Gay Lawrence")
to a reusable, domain-invariant set of abstract KG nodes:
  - 6 Coarse Entity-Type Nodes (aligned with graph_build/pyg_utils.py)
  - 5 Structural Motif Nodes (computed purely from per-query KG topology + question cues)

Zero LLM calls; works directly on existing graph JSONs (`data/hotpotqa_*_json/*.graph.json`)
or any live graph produced by `graph_build.builders.build_graph_qa`.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict, deque
from typing import Any, Dict, List, Set, Tuple

ENTITY_TYPE_NODES: List[str] = [
    "TYPE::PERSON",
    "TYPE::ORG",
    "TYPE::LOC",
    "TYPE::DATE",
    "TYPE::NUM",
    "TYPE::WORK",
]

STRUCTURAL_MOTIF_NODES: List[str] = [
    "MOTIF::1-hop-lookup",
    "MOTIF::2-hop-bridge",
    "MOTIF::entity-comparison",
    "MOTIF::numeric-aggregation",
    "MOTIF::high-distractor-subgraph",
]

ALL_ABSTRACT_NODES: List[str] = ENTITY_TYPE_NODES + STRUCTURAL_MOTIF_NODES

# Aligned with _COARSE_TYPE_MAP in graph_build/pyg_utils.py
_NER_TO_TYPE_NODE: Dict[str, str] = {
    "PERSON": "TYPE::PERSON",
    "PER": "TYPE::PERSON",
    "NORP": "TYPE::PERSON",
    "ORG": "TYPE::ORG",
    "ORGANIZATION": "TYPE::ORG",
    "FAC": "TYPE::ORG",
    "LOC": "TYPE::LOC",
    "GPE": "TYPE::LOC",
    "LOCATION": "TYPE::LOC",
    "DATE": "TYPE::DATE",
    "TIME": "TYPE::DATE",
    "CARDINAL": "TYPE::NUM",
    "ORDINAL": "TYPE::NUM",
    "QUANTITY": "TYPE::NUM",
    "MONEY": "TYPE::NUM",
    "PERCENT": "TYPE::NUM",
    "NUM": "TYPE::NUM",
    "TITLE": "TYPE::WORK",
    "WORK_OF_ART": "TYPE::WORK",
    "EVENT": "TYPE::WORK",
    "LAW": "TYPE::WORK",
    "PRODUCT": "TYPE::WORK",
}

_RE_COMPARISON = re.compile(
    r"(\b(both|same|compare|comparison|which\b.*\bor\b|more|less|older|younger|"
    r"earlier|later|first|larger|smaller|higher|lower|longer|shorter|between)\b|"
    r"(cả hai|giống nhau|khác nhau|so sánh|hay là|trước hay sau|nhiều hơn|ít hơn|lớn hơn|nhỏ hơn|cao hơn|thấp hơn|sớm hơn|muộn hơn|cùng ))",
    re.IGNORECASE,
)
_RE_NUMERIC = re.compile(
    r"(\b(how many|how much|how old|how long|what year|which year|when\b|"
    r"number of|total|count|age|born|died|founded|started|established|population|distance)\b|"
    r"(bao nhiêu|mấy|năm nào|khi nào|ngày nào|thời gian nào|thành lập|ra đời|sinh năm|mất năm|dân số|tổng số|tuổi))",
    re.IGNORECASE,
)
_RE_WHO = re.compile(
    r"(\b(who|whose|whom|author|director|actor|actress|singer|founder|president)\b|"
    r"(là ai|ai là|người nào|tác giả|đạo diễn|diễn viên|ca sĩ|nhà sáng lập|chủ tịch|tổng thống))",
    re.IGNORECASE,
)
_RE_WHERE = re.compile(
    r"(\b(where|which city|which country|which state|located|capital|region)\b|"
    r"(ở đâu|tại đâu|thành phố nào|quốc gia nào|nước nào|tỉnh nào|thủ đô|khu vực|nằm ở))",
    re.IGNORECASE,
)
_RE_ORG = re.compile(
    r"(\b(company|organization|university|band|team|studio|magazine|network|club|agency)\b|"
    r"(công ty|tổ chức|đại học|trường|ban nhạc|đội bóng|tạp chí|hãng|câu lạc bộ|cơ quan))",
    re.IGNORECASE,
)
_RE_WORK = re.compile(
    r"(\b(film|movie|book|novel|album|song|series|show|play|painting|game|award)\b|"
    r"(bộ phim|phim|cuốn sách|tiểu thuyết|album|bài hát|ca khúc|chương trình|trò chơi|giải thưởng|tác phẩm))",
    re.IGNORECASE,
)


def _compute_topology(graph: Dict[str, Any]) -> Tuple[Dict[str, int], Dict[str, int], Set[str]]:
    """Compute entity-to-entity adjacency via REL nodes, degree, and hop distance from q_ref."""
    entities = graph.get("entities") or []
    real_names = {e["id"] for e in entities if e.get("type") != "REL"}

    qhits: Set[str] = set(graph.get("question_linked_entities") or [])
    if not qhits:
        for edge in graph.get("edges") or []:
            if edge.get("rel") == "q_ref":
                if edge.get("source") == "QUESTION::q" and edge.get("target") in real_names:
                    qhits.add(edge["target"])
                elif edge.get("target") == "QUESTION::q" and edge.get("source") in real_names:
                    qhits.add(edge["source"])

    # Build entity adjacency bridged through REL nodes
    rel_to_ents: Dict[str, Set[str]] = defaultdict(set)
    for edge in graph.get("edges") or []:
        rel = str(edge.get("rel", ""))
        if not rel.startswith("inc:"):
            continue
        u, v = edge.get("source"), edge.get("target")
        if u in real_names and v not in real_names:
            rel_to_ents[v].add(u)
        elif v in real_names and u not in real_names:
            rel_to_ents[u].add(v)

    adj: Dict[str, Set[str]] = defaultdict(set)
    for group in rel_to_ents.values():
        glist = list(group)[:40]
        for i in range(len(glist)):
            for j in range(i + 1, len(glist)):
                a, b = glist[i], glist[j]
                adj[a].add(b)
                adj[b].add(a)

    degrees = {nm: len(adj.get(nm, ())) for nm in real_names}

    hop_dist: Dict[str, int] = {}
    dq: deque[str] = deque()
    for nm in qhits:
        if nm in real_names:
            hop_dist[nm] = 0
            dq.append(nm)
    while dq:
        cur = dq.popleft()
        d = hop_dist[cur]
        if d >= 4:
            continue
        for nb in adj.get(cur, ()):
            if nb not in hop_dist:
                hop_dist[nb] = d + 1
                dq.append(nb)

    return degrees, hop_dist, qhits


def extract_motifs_and_types(
    graph: Dict[str, Any],
    distractor_threshold: int = 135,
) -> Dict[str, Any]:
    """
    Extract normalized weights over the reusable Entity-Type + Structural Motif layer.

    Returns:
        {
            "entity_types": List[str],
            "motifs": List[str],
            "active_nodes": Dict[str, float],  # node_id -> normalized weight (sums to 1.0)
            "stats": Dict[str, Any],
        }
    """
    question = str(graph.get("question", "") or "")
    entities = graph.get("entities") or []
    real_entities = [e for e in entities if e.get("type") != "REL"]
    ent_type_map = {e["id"]: str(e.get("type", "ENT")).upper() for e in real_entities}

    degrees, hop_dist, qhits = _compute_topology(graph)

    hop1_ents = [nm for nm, d in hop_dist.items() if d == 1]
    hop2_ents = [nm for nm, d in hop_dist.items() if d == 2]
    entity_num = len(real_entities)

    # 1. Entity-Type activation (focused on qhits + 1-hop neighborhood + question cues)
    type_scores: Counter[str] = Counter()
    for nm in qhits:
        tn = _NER_TO_TYPE_NODE.get(ent_type_map.get(nm, ""))
        if tn:
            type_scores[tn] += 2.0
    for nm in hop1_ents:
        tn = _NER_TO_TYPE_NODE.get(ent_type_map.get(nm, ""))
        if tn:
            type_scores[tn] += 0.5

    # Question-cue priors (helps when lexical qhits are sparse or in zero-shot domains)
    if _RE_WHO.search(question):
        type_scores["TYPE::PERSON"] += 1.5
    if _RE_WHERE.search(question):
        type_scores["TYPE::LOC"] += 1.5
    if _RE_ORG.search(question):
        type_scores["TYPE::ORG"] += 1.2
    if _RE_WORK.search(question):
        type_scores["TYPE::WORK"] += 1.2
    if _RE_NUMERIC.search(question):
        if re.search(r"\b(year|when|born|died|started|founded|date)\b", question, re.IGNORECASE):
            type_scores["TYPE::DATE"] += 1.5
        else:
            type_scores["TYPE::NUM"] += 1.5

    # Keep top-3 strongest entity types so each query has a crisp type signature
    top_types = [t for t, _ in type_scores.most_common(3)]
    if not top_types:
        # Fallback to most frequent coarse type in full context
        all_counts = Counter(
            _NER_TO_TYPE_NODE[ent_type_map[e["id"]]]
            for e in real_entities
            if ent_type_map.get(e["id"]) in _NER_TO_TYPE_NODE
        )
        top_types = [t for t, _ in all_counts.most_common(2)] or ["TYPE::PERSON"]

    # 2. Structural Motif activation
    motifs: List[str] = []
    motif_weights: Dict[str, float] = {}

    is_comparison = bool(_RE_COMPARISON.search(question))
    if is_comparison:
        motifs.append("MOTIF::entity-comparison")
        motif_weights["MOTIF::entity-comparison"] = 1.8

    is_numeric = bool(_RE_NUMERIC.search(question))
    if is_numeric or ("TYPE::DATE" in top_types and "TYPE::NUM" in top_types):
        motifs.append("MOTIF::numeric-aggregation")
        motif_weights["MOTIF::numeric-aggregation"] = 1.4 if is_numeric else 0.9

    if len(hop2_ents) >= 1:
        motifs.append("MOTIF::2-hop-bridge")
        motif_weights["MOTIF::2-hop-bridge"] = 1.5
    else:
        motifs.append("MOTIF::1-hop-lookup")
        motif_weights["MOTIF::1-hop-lookup"] = 1.5

    if entity_num >= distractor_threshold:
        motifs.append("MOTIF::high-distractor-subgraph")
        motif_weights["MOTIF::high-distractor-subgraph"] = 1.0

    # Combine & normalize weights across active abstract nodes
    raw_weights: Dict[str, float] = {}
    for t in top_types:
        raw_weights[t] = max(0.5, float(type_scores.get(t, 1.0)))
    for m, w in motif_weights.items():
        raw_weights[m] = w

    total_w = sum(raw_weights.values()) or 1.0
    active_nodes = {k: v / total_w for k, v in raw_weights.items()}

    return {
        "entity_types": top_types,
        "motifs": motifs,
        "active_nodes": active_nodes,
        "stats": {
            "entity_num": entity_num,
            "qhit_num": len(qhits),
            "hop1_num": len(hop1_ents),
            "hop2_num": len(hop2_ents),
            "max_degree": max(degrees.values(), default=0),
        },
    }


def attach_abstract_layer(graph: Dict[str, Any], distractor_threshold: int = 80) -> Dict[str, Any]:
    """
    Non-destructively attach the Track #3 abstraction layer metadata (Entity-Type & Motif nodes
    plus `has_motif` / `has_type` edges from QUESTION::q) onto a graph JSON dict.
    Original surface entities and `manages` edges remain untouched.
    """
    extracted = extract_motifs_and_types(graph, distractor_threshold=distractor_threshold)
    out = dict(graph)
    out["track3_abstract"] = extracted
    return out
