# -*- coding: utf-8 -*-
import math
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

from .agents import AgentLLMConnector
from .utils import (
    cooccurrence_edges,
    extract_entities,
    extract_entities_and_semantic_edges,
    match_question_entities_sem,
    normalize_space,
    question_hit_entities,
    semantic_entity_edges,
)


def _compute_entity_graph_stats(
    real_entities: List[Dict[str, Any]],
    inc_edges: List[Tuple[str, str, str]],
    qhit_set: Set[str],
) -> Tuple[Dict[str, int], Dict[str, int]]:
    """
    Compute undirected entity-to-entity adjacency (bridged through REL nodes),
    per-entity degree, and shortest hop distance from `qhit_set` seed entities.
    """
    real_names = {e["id"] for e in real_entities}
    # Map REL node -> connected real entities (both directions)
    rel_to_ents: Dict[str, Set[str]] = defaultdict(set)
    for u, v, rel in inc_edges:
        if u in real_names and v not in real_names:
            rel_to_ents[v].add(u)
        elif v in real_names and u not in real_names:
            rel_to_ents[u].add(v)

    adj: Dict[str, Set[str]] = defaultdict(set)
    for connected in rel_to_ents.values():
        clist = list(connected)
        if len(clist) > 40:
            clist = clist[:40]
        for i in range(len(clist)):
            for j in range(i + 1, len(clist)):
                a, b = clist[i], clist[j]
                adj[a].add(b)
                adj[b].add(a)

    degrees = {e["id"]: len(adj.get(e["id"], ())) for e in real_entities}

    hop_dist: Dict[str, int] = {}
    dq = deque()
    for name in qhit_set:
        if name in real_names:
            hop_dist[name] = 0
            dq.append(name)
    while dq:
        cur = dq.popleft()
        d = hop_dist[cur]
        if d >= 4:
            continue
        for nb in adj.get(cur, ()):
            if nb not in hop_dist:
                hop_dist[nb] = d + 1
                dq.append(nb)

    return degrees, hop_dist


def _agent_profile_text(ag: Dict[str, Any]) -> str:
    parts = []
    if ag.get("backbone_desc"):
        parts.append(str(ag["backbone_desc"]))
    elif ag.get("backbone_id"):
        parts.append(f"Backbone: {ag['backbone_id']}")
    if ag.get("role"):
        parts.append(f"Role: {ag['role']}")
    if ag.get("prompt"):
        parts.append(str(ag["prompt"])[:320])
    return " | ".join(parts) if parts else str(ag.get("id", ""))


# Strategy-specific structural-semantic weights:
# (w_qsim, w_qhit, w_hop1, w_hop2, w_deg, w_freq, w_agsim, use_mmr)
_STRATEGY_PROFILES: Dict[str, Tuple[float, float, float, float, float, float, float, bool]] = {
    "raw":           (0.42, 0.30, 0.16, 0.02, 0.04, 0.04, 0.02, False),
    "cot":           (0.24, 0.12, 0.18, 0.24, 0.14, 0.04, 0.04, False),
    "sc":            (0.30, 0.16, 0.12, 0.08, 0.10, 0.20, 0.04, False),
    "mad":           (0.26, 0.14, 0.14, 0.16, 0.12, 0.08, 0.10, True),
    "react_reflect": (0.34, 0.18, 0.18, 0.10, 0.14, 0.02, 0.04, False),
    "summary":       (0.22, 0.14, 0.14, 0.12, 0.24, 0.10, 0.04, False),
}


def agent_init_links_zero_llm(
    agents: List[Dict[str, Any]],
    question: str,
    real_entities: List[Dict[str, Any]],
    embedder,
    degrees: Dict[str, int],
    hop_dist: Dict[str, int],
    qhit_set: Set[str],
    add_edge_fn=None,
) -> Dict[str, List[str]]:
    """
    H5: Zero-LLM Strategy-Aligned Semantic-Structural Agent->Entity Linking.
    Eliminates 24 LLM calls per query while constructing distinct, strategy-faithful subgraphs
    using query-entity semantic similarity, shortest-path hop distances from q_ref, graph centrality,
    mention salience, agent-profile cosine similarity, and MMR diversity (for `mad`).
    """
    agent_entity_links: Dict[str, List[str]] = {}
    if not real_entities:
        for ag in agents:
            agent_entity_links[ag["id"]] = []
        return agent_entity_links

    ent_names = [e["id"] for e in real_entities]
    ent_texts = [f"{e.get('type', 'ENT')}: {e['id']}" for e in real_entities]
    N = len(ent_names)

    # Precompute normalized structural signals
    max_log_m = max((math.log1p(int(e.get("mentions", 1))) for e in real_entities), default=1.0) or 1.0
    max_log_d = max((math.log1p(int(degrees.get(e["id"], 0))) for e in real_entities), default=1.0) or 1.0

    qhit_vec = np.array([1.0 if nm in qhit_set else 0.0 for nm in ent_names], dtype=np.float32)
    hop1_vec = np.array([1.0 if hop_dist.get(nm, 99) == 1 else 0.0 for nm in ent_names], dtype=np.float32)
    hop2_vec = np.array([1.0 if hop_dist.get(nm, 99) == 2 else 0.0 for nm in ent_names], dtype=np.float32)
    deg_vec = np.array([math.log1p(int(degrees.get(nm, 0))) / max_log_d for nm in ent_names], dtype=np.float32)
    freq_vec = np.array([math.log1p(int(e.get("mentions", 1))) / max_log_m for e in real_entities], dtype=np.float32)

    # Precompute dense semantic embeddings once per sample (0 LLM calls)
    if embedder is not None:
        try:
            q_emb = np.asarray(embedder.encode([question], normalize_embeddings=True, role="query"))[0]
            e_embs = np.asarray(embedder.encode(ent_texts, normalize_embeddings=True, role="passage"))
            ag_texts = [_agent_profile_text(ag) for ag in agents]
            ag_embs = np.asarray(embedder.encode(ag_texts, normalize_embeddings=True, role="passage"))
        except TypeError:
            q_emb = np.asarray(embedder.encode([question], normalize_embeddings=True))[0]
            e_embs = np.asarray(embedder.encode(ent_texts, normalize_embeddings=True))
            ag_texts = [_agent_profile_text(ag) for ag in agents]
            ag_embs = np.asarray(embedder.encode(ag_texts, normalize_embeddings=True))

        q_sims = np.clip(e_embs @ q_emb, 0.0, 1.0).astype(np.float32)
        ag_sim_mat = np.clip(ag_embs @ e_embs.T, 0.0, 1.0).astype(np.float32)
        ee_sim_mat = (e_embs @ e_embs.T).astype(np.float32) if N <= 400 else None
    else:
        q_sims = np.zeros(N, dtype=np.float32)
        ag_sim_mat = np.zeros((len(agents), N), dtype=np.float32)
        ee_sim_mat = None

    for ag_idx, ag in enumerate(agents):
        ag_id = ag["id"]
        strat = str(ag.get("strategy") or ag.get("role") or "raw").strip().lower()
        # Normalize role alias -> strategy key
        alias = {
            "retriever": "raw",
            "reasoner": "cot",
            "self_consistency": "sc",
            "debate": "mad",
            "self_critique": "react_reflect",
            "summarizer": "summary",
        }
        strat = alias.get(strat, strat)
        if strat not in _STRATEGY_PROFILES:
            # Parse from agent ID suffix if needed
            for cand_s in _STRATEGY_PROFILES:
                if ag_id.lower().endswith(f"::{cand_s}"):
                    strat = cand_s
                    break
        w_qs, w_qh, w_h1, w_h2, w_deg, w_fr, w_ag, use_mmr = _STRATEGY_PROFILES.get(
            strat, _STRATEGY_PROFILES["raw"]
        )

        # Tiny deterministic backbone offset (using ag_sims) keeps 4 backbones subtly distinct
        scores = (
            w_qs * q_sims
            + w_qh * qhit_vec
            + w_h1 * hop1_vec
            + w_h2 * hop2_vec
            + w_deg * deg_vec
            + w_fr * freq_vec
            + w_ag * ag_sim_mat[ag_idx]
        )

        # For `react_reflect`, bonus for relation-supported entities (degree >= 1)
        if strat == "react_reflect":
            scores = scores + 0.08 * (deg_vec > 0).astype(np.float32)

        top_k = min(int(ag.get("top_k", 25)), N)
        if use_mmr and ee_sim_mat is not None and top_k > 1:
            # Maximal Marginal Relevance (lambda=0.72) for `mad` debate diversity
            cand_pool = list(np.argsort(-scores)[: min(N, max(top_k * 3, 60))])
            chosen_idx: List[int] = [cand_pool[0]]
            rem = cand_pool[1:]
            lam = 0.72
            while len(chosen_idx) < top_k and rem:
                best_j = None
                best_val = -1e9
                for j in rem:
                    max_red = max(float(ee_sim_mat[j, c]) for c in chosen_idx)
                    val = lam * float(scores[j]) - (1.0 - lam) * max_red
                    if val > best_val:
                        best_val = val
                        best_j = j
                if best_j is None:
                    break
                chosen_idx.append(best_j)
                rem.remove(best_j)
            picked = [ent_names[i] for i in chosen_idx]
        else:
            order = np.argsort(-scores)[:top_k]
            picked = [ent_names[int(i)] for i in order]

        if add_edge_fn and picked:
            for name in picked:
                add_edge_fn(ag_id, name, "manages", True)
                add_edge_fn(name, ag_id, "managed_by", True)
        agent_entity_links[ag_id] = picked

    return agent_entity_links


# ===== Pure synchronous: use a thread pool inside each sample to concurrently call multiple agents' LLMs =====
def agent_init_links_threaded(
    agents: List[Dict[str, Any]],
    question: str,
    context: str,
    entities: list,
    llm_connector: AgentLLMConnector,
    rel_triples_for_prompt=None,
    add_edge_fn=None,
    max_agent_workers: int = 12,
    replica_idx: Optional[int] = None,
    fix_kg_llm: bool = False,
) -> Dict[str, List[str]]:
    """
    Synchronous + thread-pool agent->entity initialization (24x LLM mode).
    When `fix_kg_llm=True`, fixes BASELINE_NOTES #3 by passing `rel_triples_for_prompt`
    and populated `is_qhit` flags into `llm_connector.choose()`.
    """
    ent_meta = {
        e["id"]: {
            "type": e.get("type", "UNK"),
            "mentions": int(e.get("mentions", 0)),
            "is_support": 0,
            "is_qhit": int(e.get("is_qhit", 0)),
        }
        for e in entities
    }
    ent_names = [e["id"] for e in entities]

    agent_entity_links: Dict[str, List[str]] = {}
    max_agent_workers = max(1, int(max_agent_workers))

    def _choose(ag: Dict[str, Any]) -> Tuple[str, List[str]]:
        picked = llm_connector.choose(
            ag,
            question,
            context,
            ent_names,
            ent_meta,
            rel_triples=(rel_triples_for_prompt if fix_kg_llm else None),
            replica_idx=replica_idx,
        )
        top_k = int(ag.get("top_k", 20))
        if isinstance(picked, (list, tuple)):
            picked = list(picked)[:top_k]
        else:
            picked = []
        if add_edge_fn and picked:
            for name in picked:
                add_edge_fn(ag["id"], name, "manages", True)
                add_edge_fn(name, ag["id"], "managed_by", True)
        return ag["id"], picked

    with ThreadPoolExecutor(max_workers=max_agent_workers) as ex:
        futs = {ex.submit(_choose, ag): ag["id"] for ag in agents}
        for fut in as_completed(futs):
            agid = futs[fut]
            try:
                agid, chosen = fut.result()
            except Exception as e:
                print(f"[Error] Agent {agid} choose() failed:", e)
                chosen = []
            agent_entity_links[agid] = chosen

    return agent_entity_links


def build_graph_qa(
    sample: Dict[str, Any],
    nlp,
    embedder,
    agents: List[Dict[str, Any]],
    llm_connector: AgentLLMConnector,
    window_size: int = 0,
    top_k_sem: int = 6,
    min_sim: float = 0.35,
    use_llm: bool = True,
    preextracted: Optional[Tuple[list, list, list]] = None,
    max_agent_workers: int = 12,
    replica_idx: Optional[int] = None,
    kg_mode: str = "llm",              # "llm" (Baseline / fixed 24x LLM) | "zero_llm" (H5)
    fix_kg_llm: bool = False,          # True: pass rel_triples & is_qhit to LLM choose()
    bidirectional_rel: bool = False,   # True: add inc:src_rev and inc:tgt_rev (H1)
    sem_qref: bool = False,            # True: union lexical + semantic q_ref (H1)
) -> Optional[Dict[str, Any]]:
    question = normalize_space(sample.get("question", ""))
    context = normalize_space(sample.get("context", "") or question)
    answer = sample.get("answer")
    if not question:
        return None

    # —— Entity and relation extraction ——
    if preextracted is not None:
        ents_raw, inc_edges, triples_for_prompt = preextracted
    else:
        ents_raw, inc_edges, triples_for_prompt = extract_entities_and_semantic_edges(
            nlp, context, max_entities=800
        )

    # Collect entities (including relation nodes)
    entities, seen = [], set()
    for e in ents_raw:
        eid = normalize_space(e.get("id", ""))
        if not eid or eid in seen:
            continue
        seen.add(eid)
        rec = {
            "id": eid,
            "type": e.get("type", "ENT"),
            "mentions": int(e.get("mentions", 1)),
            "is_positive": 0,
        }
        if e.get("type") == "REL":
            rec["rel"] = e.get("rel", eid)
        entities.append(rec)

    rel_num = sum(int(e.get("mentions", 1)) for e in entities if e.get("type") == "REL")
    entity_num = sum(1 for e in entities if e.get("type") != "REL")
    # Defensive safeguard: guarantee at least 1 real entity node so PyG HGTConv never sees [0, D]
    if entity_num == 0:
        fallback_ent = normalize_space(question[:80]) or "CONTEXT_ENTITY"
        entities.append({"id": fallback_ent, "type": "ENT", "mentions": 1, "is_positive": 0})
        entity_num = 1
    real_entities = [e for e in entities if e.get("type") != "REL"]
    real_entity_names = {e["id"] for e in real_entities}

    edges: List[Dict[str, Any]] = []
    frozen_rels, trainable_rels = set(), set()

    def add(u, v, rel, frozen=True):
        edges.append({"source": u, "target": v, "rel": rel, "frozen": bool(frozen)})
        (frozen_rels if frozen else trainable_rels).add(rel)

    # Edge-as-node incoming edges (+ optional reverse edges for bidirectional multi-hop message passing)
    for (src, tgt, rel) in inc_edges:
        add(src, tgt, rel, True)
        if bidirectional_rel:
            if rel == "inc:src":
                add(tgt, src, "inc:src_rev", True)
            elif rel == "inc:tgt":
                add(tgt, src, "inc:tgt_rev", True)

    rel_triples_for_prompt: List[Tuple[str, str, str]] = list(triples_for_prompt)

    # QUESTION ↔ Entities (lexical hit + optional semantic q_ref)
    qhits = question_hit_entities(question, [{"id": n} for n in real_entity_names])
    if sem_qref and embedder is not None and real_entities:
        sem_hits = match_question_entities_sem(
            embedder, question, real_entities, top_k_sem=top_k_sem, min_sim=min_sim
        )
        qhits = qhits | sem_hits
    qhit_list = sorted(qhits)
    for name in qhit_list:
        add("QUESTION::q", name, "q_ref", True)
        add(name, "QUESTION::q", "q_ref", True)
    question_entity_num = len(qhit_list)

    # Compute structural graph stats & annotate entity dicts (used by fix_kg_llm, zero_llm, and struct_feat)
    degrees, hop_dist = _compute_entity_graph_stats(real_entities, inc_edges, qhits)
    if fix_kg_llm or kg_mode == "zero_llm":
        for e in real_entities:
            e["is_qhit"] = 1 if e["id"] in qhits else 0
            e["degree"] = int(degrees.get(e["id"], 0))
            e["hop_dist"] = int(hop_dist.get(e["id"], 99))

    # —— Agent initialization: Zero-LLM (H5) vs 24x LLM ——
    if kg_mode == "zero_llm":
        agent_entity_links = agent_init_links_zero_llm(
            agents=agents,
            question=question,
            real_entities=real_entities,
            embedder=embedder,
            degrees=degrees,
            hop_dist=hop_dist,
            qhit_set=qhits,
            add_edge_fn=lambda a, b, rel, frozen: add(a, b, rel, frozen),
        )
    else:
        agent_entity_links = agent_init_links_threaded(
            agents=agents,
            question=question,
            context=context,
            entities=real_entities,
            llm_connector=llm_connector,
            rel_triples_for_prompt=rel_triples_for_prompt,
            add_edge_fn=lambda a, b, rel, frozen: add(a, b, rel, frozen),
            max_agent_workers=max_agent_workers,
            replica_idx=replica_idx,
            fix_kg_llm=fix_kg_llm,
        )
    agent_entity_num = sum(len(v) for v in agent_entity_links.values())

    # Trainable q2agent candidates
    for ag in agents:
        add("QUESTION::q", ag["id"], "q2agent", False)
        add(ag["id"], "QUESTION::q", "q2agent_rev", False)

    return {
        "question": question,
        "answer": answer,
        "context": context,
        "entity_num": entity_num,
        "rel_num": rel_num,
        "agent_entity_num": agent_entity_num,
        "question_entity_num": question_entity_num,
        "entities": entities,
        "agents": agents,
        "edges": edges,
        "agent_entity_links": agent_entity_links,
        "question_linked_entities": qhit_list,
        "rel_triples": rel_triples_for_prompt,
        "meta": {
            "id": sample.get("id"),
            "kg_mode": kg_mode,
            "fix_kg_llm": bool(fix_kg_llm),
            "bidirectional_rel": bool(bidirectional_rel),
            "sem_qref": bool(sem_qref),
            "frozen_rels": sorted(frozen_rels),
            "trainable_rels": sorted(trainable_rels),
        },
    }
