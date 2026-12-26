# -*- coding: utf-8 -*-
"""
Evidence sentence selection for the two-agent exchange system (TF-IDF vs Entity-Pair KG).

Contract rules (plan_he_thong_moi §3 & §5):
  - Always select top-k (default 2) sentences ONLY from the passage text the agents actually read (`q["views"][VIEW[task]]`).
  - Use the exact same sentence splitter for TF-IDF and KG.
  - Entity-KG evidence MUST ignore all relation nodes (`type == "REL"`) and relation/predicate strings,
    because 27% of verb relation names vary across extraction runs (entity pairs are deterministic).
  - When an answer is yes/no, invalid, unlinked to the KG, or matches no sentence, fall back to TF-IDF
    and explicitly flag `kg_used = False` and `fallback_to_tfidf = True`.
"""
import importlib.util
import os
import re
from collections import deque
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    from graph_build.utils import question_hit_entities
except ModuleNotFoundError:
    # Load graph_build/utils.py directly without triggering graph_build/__init__.py (which imports openai/torch_geometric)
    _utils_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "improved", "graph_build", "utils.py"))
    _spec = importlib.util.spec_from_file_location("_gb_utils_standalone", _utils_path)
    _mod = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)
    question_hit_entities = _mod.question_hit_entities

from agentrouter_train.answer_scorer import _STOP
from .debate_config import EVIDENCE_TOP_K, VIEW, YES_NO_CANON, answers_agree, clean_answer, is_valid_answer
from agentrouter_train.text_utils import canon_for_match, normalize_space

_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def split_sentences(view_text: str, min_len: int = 16) -> List[str]:
    """Deterministic sentence splitter shared by TF-IDF and KG."""
    raw = str(view_text or "").strip()
    if not raw:
        return []
    sents: List[str] = []
    for para in raw.split("\n\n"):
        para = para.strip()
        if not para:
            continue
        for s in _SENT_SPLIT_RE.split(para):
            s = normalize_space(s)
            if len(s) >= min_len:
                sents.append(s)
    if sents:
        return sents
    # Fallback when a short view has no sentence >= min_len
    return [normalize_space(p) for p in raw.splitlines() if p.strip()]


class TfidfSentenceIndex:
    """Fits TF-IDF (1-2 grams, sublinear TF) once per question on the sentences inside the read view."""

    def __init__(self, question: str, sents: Sequence[str]):
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.question = str(question or "")
        self.sents = list(sents)
        self._matrix = None
        self._vec = None
        if self.sents:
            self._vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit(self.sents + [self.question])
            self._matrix = self._vec.transform(self.sents)

    def select(self, answer: str, k: int = EVIDENCE_TOP_K) -> Dict[str, object]:
        if not self.sents or self._vec is None or self._matrix is None:
            return {"indices": [], "sentences": []}
        query = f"{self.question} {answer}".strip()
        scores = (self._vec.transform([query]) @ self._matrix.T).toarray()[0]
        top_k = min(int(k), len(self.sents))
        idx = np.argsort(-scores, kind="stable")[:top_k].tolist()
        return {"indices": idx, "sentences": [self.sents[i] for i in idx]}


class EntityPairGraph:
    """
    Undirected entity-pair graph built strictly from entity nodes (ignoring all REL nodes and predicate names).
    Supports both 3-tuple `(ents, inc_edges, triples)` and 2-tuple `(ents, inc_edges)` entries from `extract.json`.
    """

    def __init__(self, question: str, extract_entry):
        self.question = str(question or "")
        self.nodes: List[str] = []          # canonical entity names
        self.raw_names: List[str] = []      # original entity display strings
        self.name_to_idx: Dict[str, int] = {}
        self.adj: List[set] = []
        self.seeds: set = set()

        if not extract_entry:
            return

        ents = extract_entry[0] if len(extract_entry) >= 1 else []
        inc_edges = extract_entry[1] if len(extract_entry) >= 2 else []
        triples = extract_entry[2] if len(extract_entry) >= 3 else None

        non_rel_ents = []
        for e in ents:
            if not isinstance(e, dict) or e.get("type") == "REL":
                continue
            eid = normalize_space(e.get("id", ""))
            ckey = canon_for_match(eid)
            if not ckey or ckey in self.name_to_idx:
                continue
            idx = len(self.nodes)
            self.nodes.append(ckey)
            self.raw_names.append(eid)
            self.name_to_idx[ckey] = idx
            self.adj.append(set())
            non_rel_ents.append(e)

        # Build undirected entity-pair edges WITHOUT ever reading relation/predicate strings.
        if triples:
            for tr in triples:
                if len(tr) < 3:
                    continue
                self._add_pair(tr[0], tr[2])
        elif inc_edges:
            rel_src: Dict[str, set] = {}
            rel_tgt: Dict[str, set] = {}
            for edge in inc_edges:
                if len(edge) < 3:
                    continue
                u, v, etype = edge[0], edge[1], str(edge[2])
                if etype == "inc:src":
                    rel_src.setdefault(str(v), set()).add(str(u))
                elif etype == "inc:tgt":
                    rel_tgt.setdefault(str(u), set()).add(str(v))
                elif canon_for_match(str(u)) in self.name_to_idx and canon_for_match(str(v)) in self.name_to_idx:
                    self._add_pair(u, v)
            for rel_node in set(rel_src) | set(rel_tgt):
                for a in rel_src.get(rel_node, ()):
                    for b in rel_tgt.get(rel_node, ()):
                        self._add_pair(a, b)

        # Question seed entities: combine repo's `question_hit_entities` with exact canonical substring matches.
        q_pad = f" {canon_for_match(self.question)} "
        for hit_id in question_hit_entities(self.question, non_rel_ents):
            ck = canon_for_match(hit_id)
            if ck in self.name_to_idx:
                self.seeds.add(self.name_to_idx[ck])
        for i, name in enumerate(self.nodes):
            if name and f" {name} " in q_pad:
                self.seeds.add(i)

    def _add_pair(self, a: str, b: str) -> None:
        ia = self.name_to_idx.get(canon_for_match(a))
        ib = self.name_to_idx.get(canon_for_match(b))
        if ia is not None and ib is not None and ia != ib:
            self.adj[ia].add(ib)
            self.adj[ib].add(ia)

    def link(self, answer: str) -> Tuple[List[int], str]:
        """Link an answer string to entity indices. Returns `(indices, match_kind)` where kind in ('exact','partial','none')."""
        key = canon_for_match(answer)
        if not key or key in YES_NO_CANON:
            return [], "none"
        if key in self.name_to_idx:
            return [self.name_to_idx[key]], "exact"

        # Partial substring match (longer entity or answer overlaps)
        padded_key = f" {key} "
        sub_hits: List[Tuple[int, int]] = []
        for i, name in enumerate(self.nodes):
            if len(name) < 2:
                continue
            if f" {name} " in padded_key or (len(key) >= 3 and key in f" {name} "):
                sub_hits.append((len(name), i))
        if sub_hits:
            sub_hits.sort(reverse=True)
            best_len = sub_hits[0][0]
            picked = [i for ln, i in sub_hits if ln == best_len or ln >= 0.7 * best_len][:3]
            return picked, "partial"

        # Content-token overlap fallback (excluding stopwords)
        a_toks = {t for t in key.split() if len(t) >= 2 and t not in _STOP}
        if not a_toks:
            return [], "none"
        tok_hits: List[Tuple[float, int, int]] = []
        for i, name in enumerate(self.nodes):
            n_toks = {t for t in name.split() if len(t) >= 2 and t not in _STOP}
            inter = a_toks & n_toks
            if inter:
                score = len(inter) / len(a_toks | n_toks)
                if score >= 0.34:
                    tok_hits.append((score, len(inter), i))
        if tok_hits:
            tok_hits.sort(reverse=True)
            return [i for _, _, i in tok_hits[:2]], "partial"
        return [], "none"

    def shortest_path_to_seed(self, start_nodes: Sequence[int]) -> Tuple[List[int], bool]:
        """BFS from `start_nodes` to any question seed entity."""
        if not start_nodes or not self.seeds:
            return [], False
        prev: Dict[int, Optional[int]] = {}
        dq = deque()
        for n in start_nodes:
            if n not in prev:
                prev[n] = None
                dq.append(n)
                if n in self.seeds:
                    return [n], True
        while dq:
            u = dq.popleft()
            for w in sorted(self.adj[u]):
                if w not in prev:
                    prev[w] = u
                    if w in self.seeds:
                        path: List[int] = []
                        cur: Optional[int] = w
                        while cur is not None:
                            path.append(cur)
                            cur = prev[cur]
                        path.reverse()
                        return path, True
                    dq.append(w)
        return [], False


def select_kg_evidence(
    question: str,
    answer: str,
    sents: Sequence[str],
    extract_entry,
    tfidf_index: Optional[TfidfSentenceIndex] = None,
    k: int = EVIDENCE_TOP_K,
    task: str = "",
) -> Dict[str, object]:
    """
    Select top-k evidence sentences using the entity-pair KG, falling back cleanly to TF-IDF
    when the answer is yes/no, invalid, unlinked, or matches no sentence in `sents`.
    """
    clean_ans = clean_answer(answer, task, question) if task else str(answer or "")
    key = canon_for_match(clean_ans)
    tf_idx = tfidf_index if tfidf_index is not None else TfidfSentenceIndex(question, sents)

    def _fallback(reason: str, linked: bool = False, match_kind: str = "none", has_path: bool = False) -> Dict[str, object]:
        tf = tf_idx.select(answer, k=k)
        return {
            "indices": tf["indices"],
            "sentences": tf["sentences"],
            "kg_linked": linked,
            "kg_match": match_kind,
            "kg_has_path": has_path,
            "kg_used": False,
            "fallback_to_tfidf": True,
            "fallback_reason": reason,
        }

    if not sents:
        return _fallback("no_sentences")
    if task and not is_valid_answer(answer, task, question):
        return _fallback("invalid_answer")
    if not key or key in YES_NO_CANON:
        return _fallback("yes_no_answer")

    graph = EntityPairGraph(question, extract_entry)
    nodes, match_kind = graph.link(clean_ans)
    if not nodes:
        return _fallback("unlinked")

    path, has_path = graph.shortest_path_to_seed(nodes)
    cs = [f" {canon_for_match(s)} " for s in sents]
    scores = np.zeros(len(sents), dtype=float)

    for u, v in zip(path, path[1:]):
        nu, nv = f" {graph.nodes[u]} ", f" {graph.nodes[v]} "
        for idx, s in enumerate(cs):
            if nu in s and nv in s:
                scores[idx] += 2.0

    linked_names = [f" {graph.nodes[n]} " for n in nodes]
    answer_or_path_hit = bool(scores.max() > 0.0)
    for idx, s in enumerate(cs):
        if any(ln in s for ln in linked_names):
            scores[idx] += 1.0
            answer_or_path_hit = True

    if not answer_or_path_hit:
        return _fallback("no_sentence_hit", linked=True, match_kind=match_kind, has_path=has_path)

    seed_names = [f" {graph.nodes[s]} " for s in sorted(graph.seeds)]
    if seed_names:
        for idx, s in enumerate(cs):
            hit_q = sum(1 for sn in seed_names if sn in s)
            scores[idx] += 0.3 * min(3, hit_q)

    top_k = min(int(k), len(sents))
    picked = np.argsort(-scores, kind="stable")[:top_k].tolist()
    return {
        "indices": picked,
        "sentences": [sents[i] for i in picked],
        "kg_linked": True,
        "kg_match": match_kind,
        "kg_has_path": has_path,
        "kg_used": True,
        "fallback_to_tfidf": False,
        "fallback_reason": "",
    }


def diagnose_evidence_overlap(
    questions: Sequence[dict],
    a1_list: Sequence[str],
    a2_list: Sequence[str],
    extract_map: Dict[str, object],
    task: str,
    gold_evidence_map: Optional[Dict[str, Sequence[str]]] = None,
    k: int = EVIDENCE_TOP_K,
) -> Dict[str, object]:
    """
    Đợt 0 diagnostic: measure overlap, link rate, shortest-path rate, fallback rate,
    and optional gold sentence recall between TF-IDF and Entity-Pair KG across disagreeing answers.
    """
    n_disagree = 0
    n_yesno_pair = 0
    n_answers = 0
    n_exact = 0
    n_partial = 0
    n_path = 0
    n_kg_used = 0
    n_fallback = 0
    same_set: List[float] = []
    jaccards: List[float] = []
    recall_tfidf: List[float] = []
    recall_kg: List[float] = []
    same_set_kg_active: List[float] = []
    jaccards_kg_active: List[float] = []

    for q, a1, a2 in zip(questions, a1_list, a2_list):
        if answers_agree(a1, a2, task, q["question"]):
            continue
        n_disagree += 1
        c1 = canon_for_match(clean_answer(a1, task, q["question"]))
        c2 = canon_for_match(clean_answer(a2, task, q["question"]))
        if c1 in YES_NO_CANON or c2 in YES_NO_CANON:
            n_yesno_pair += 1
            continue

        if "view_text" in q:
            view_text = q["view_text"]
        elif task in VIEW and VIEW[task] in q["views"]:
            view_text = q["views"][VIEW[task]]
        else:
            view_text = q["views"][next(iter(q["views"]))]
        sents = split_sentences(view_text)
        tf_idx = TfidfSentenceIndex(q["question"], sents)
        ext_entry = extract_map.get(q["qid"])
        cs = [f" {canon_for_match(s)} " for s in sents]

        gold_sents = [canon_for_match(s) for s in (gold_evidence_map or {}).get(q["qid"], [])]
        is_gold = np.array([any(g and (g in s or s.strip() in g) for g in gold_sents) for s in cs], dtype=bool) if gold_sents else None

        for ans in (a1, a2):
            n_answers += 1
            tf = tf_idx.select(ans, k=k)
            kg = select_kg_evidence(q["question"], ans, sents, ext_entry, tfidf_index=tf_idx, k=k, task=task)
            if kg["kg_match"] == "exact":
                n_exact += 1
            elif kg["kg_match"] == "partial":
                n_partial += 1
            if kg["kg_has_path"]:
                n_path += 1
            if kg["kg_used"]:
                n_kg_used += 1
            else:
                n_fallback += 1

            s_tf = set(tf["indices"])
            s_kg = set(kg["indices"])
            union = s_tf | s_kg
            jac = (len(s_tf & s_kg) / len(union)) if union else 1.0
            eq = float(s_tf == s_kg)
            same_set.append(eq)
            jaccards.append(jac)
            if kg["kg_used"]:
                same_set_kg_active.append(eq)
                jaccards_kg_active.append(jac)
            if is_gold is not None and is_gold.sum() > 0:
                denom = min(int(k), int(is_gold.sum()))
                recall_tfidf.append(float(is_gold[list(s_tf)].sum()) / denom if s_tf else 0.0)
                recall_kg.append(float(is_gold[list(s_kg)].sum()) / denom if s_kg else 0.0)

    denom = max(n_answers, 1)
    return {
        "task": task,
        "n_questions": len(questions),
        "n_disagree": n_disagree,
        "n_yesno_disagree_skipped": n_yesno_pair,
        "n_answers_evaluated": n_answers,
        "exact_link_rate": round(n_exact / denom, 4),
        "partial_link_rate": round(n_partial / denom, 4),
        "path_to_question_rate": round(n_path / denom, 4),
        "kg_used_rate": round(n_kg_used / denom, 4),
        "fallback_to_tfidf_rate": round(n_fallback / denom, 4),
        "same_top_k_rate": round(float(np.mean(same_set)) if same_set else 0.0, 4),
        "mean_jaccard": round(float(np.mean(jaccards)) if jaccards else 0.0, 4),
        "kg_active_same_top_k_rate": round(float(np.mean(same_set_kg_active)) if same_set_kg_active else 0.0, 4),
        "kg_active_mean_jaccard": round(float(np.mean(jaccards_kg_active)) if jaccards_kg_active else 0.0, 4),
        "gold_recall_n": len(recall_tfidf),
        "gold_recall_tfidf": round(float(np.mean(recall_tfidf)) if recall_tfidf else 0.0, 4) if recall_tfidf else None,
        "gold_recall_kg": round(float(np.mean(recall_kg)) if recall_kg else 0.0, 4) if recall_kg else None,
    }
