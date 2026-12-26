import re, hashlib
from typing import List, Dict, Any, Tuple, Set, Optional
import numpy as np

_space_re = re.compile(r"\s+")
def normalize_space(t: str) -> str:
    return _space_re.sub(" ", str(t).strip())

def md5(s: str) -> str:
    return hashlib.md5(s.encode("utf-8")).hexdigest()[:12]

def hash_vec(text: str, dim=64):
    h = int(hashlib.md5(text.encode()).hexdigest(), 16)
    rng = np.random.default_rng(h % (2**32))
    v = rng.standard_normal(dim)
    v /= (np.linalg.norm(v) + 1e-9)
    return v

def extract_entities(nlp, text: str, max_entities=800):
    doc = nlp(text)
    ents=[]; seen={}
    for ent in doc.ents:
        name = normalize_space(ent.text)
        if not name: continue
        key = name.lower()
        if key not in seen:
            ents.append({"id": name, "type": ent.label_, "mentions": 1})
            seen[key] = len(ents)-1
        else:
            ents[seen[key]]["mentions"] += 1
        if len(ents) >= max_entities: break
    return ents

def semantic_entity_edges(nlp, text: str, max_per_pair: int = 1):
    """
    Extract coarse-grained relations between entity pairs using dependency paths
    (prefer verb tokens; otherwise use key dependency labels).
    Return deduplicated (a, b, rel) (a <= b). The caller will add bidirectional edges.
    """
    doc = nlp(text)
    raw = {}
    for sent in doc.sents:
        ents = [e for e in sent.ents if e.text.strip()]
        if len(ents) < 2: continue
        for i in range(len(ents)):
            for j in range(i+1, len(ents)):
                a = normalize_space(ents[i].text); b = normalize_space(ents[j].text)
                if not a or not b or a.lower()==b.lower(): continue
                ha, hb = ents[i].root, ents[j].root
                cand = []
                tokens = set([ha, hb] + list(ha.ancestors) + list(hb.ancestors))
                for t in tokens:
                    if t.pos_ == "VERB": cand.append(f"verb:{t.lemma_.lower()}")
                for t in tokens:
                    if t.dep_ in ("prep","appos","attr","nsubj","dobj","pobj","conj"):
                        cand.append(f"dep:{t.dep_.lower()}")
                rel = next((c for c in cand if c.startswith("verb:")), None) \
                      or next((c for c in cand if c.startswith("dep:")), None) \
                      or "dep:related"
                key = tuple(sorted((a,b)))
                if key not in raw: raw[key] = rel
    return [(a,b,rel) for (a,b),rel in raw.items()]


def extract_entities_and_semantic_edges(nlp, text: str, max_entities=800, max_per_pair: int = 1):
    """
    Edge-as-node (relation node id = semantic string):
      Returns:
        ents: original entities + relation nodes ({id: rel, type: "REL", mentions: count})
        inc_edges: [(a, rel, "inc:src"), (rel, b, "inc:tgt"), ...]
        triples_for_prompt: [(a, rel, b), ...] for LLM prompting
    """
    doc = nlp(text)
    return extract_entities_and_semantic_edges_from_doc(doc, max_entities=max_entities, max_per_pair=max_per_pair)


def extract_entities_and_semantic_edges_from_doc(doc, max_entities=800, max_per_pair: int = 1):
    import re
    from collections import defaultdict

    def normalize_rel(rel: str) -> str:
        rel = (rel or "").strip().lower()
        rel = re.sub(r"\s+", " ", rel)
        return rel or "dep:related"

    # === Entity extraction (consistent with original logic) ===
    ents = []
    seen_entity = {}
    for ent in doc.ents:
        name = normalize_space(ent.text)
        if not name:
            continue
        key = name.lower()
        if key not in seen_entity:
            ents.append({"id": name, "type": ent.label_ or "ENT", "mentions": 1})
            seen_entity[key] = len(ents) - 1
        else:
            ents[seen_entity[key]]["mentions"] += 1
        if len(seen_entity) >= max_entities:
            break

    # === In-sentence (a,b,rel) extraction (keep left-to-right order) ===
    pair2rel = {}  # key=(a,b) -> rel (at most one per pair)
    for sent in doc.sents:
        sent_ents = [e for e in sent.ents if e.text.strip()]
        if len(sent_ents) < 2:
            continue
        for i in range(len(sent_ents)):
            for j in range(i + 1, len(sent_ents)):
                a = normalize_space(sent_ents[i].text)
                b = normalize_space(sent_ents[j].text)
                if (not a) or (not b) or (a.lower() == b.lower()):
                    continue

                ha, hb = sent_ents[i].root, sent_ents[j].root
                cand = []
                tokens = set([ha, hb] + list(ha.ancestors) + list(hb.ancestors))
                for t in tokens:
                    if t.pos_ == "VERB":
                        cand.append(f"verb:{t.lemma_.lower()}")
                for t in tokens:
                    if t.dep_ in ("prep", "appos", "attr", "nsubj", "dobj", "pobj", "conj"):
                        cand.append(f"dep:{t.dep_.lower()}")

                rel = next((c for c in cand if c.startswith("verb:")), None) \
                      or next((c for c in cand if c.startswith("dep:")), None) \
                      or "dep:related"

                key = (a, b)
                if key not in pair2rel:
                    pair2rel[key] = normalize_rel(rel)

    # === Construct relation nodes (id = rel semantic string) and incident edges ===
    rel_mentions = defaultdict(int)
    for (a, b), rel in pair2rel.items():
        rel_mentions[rel] += 1

    # Relation nodes: type="REL", do not include src/tgt; id is the rel semantic string
    added_rels = set()
    for rel, m in rel_mentions.items():
        if rel in added_rels:
            continue
        ents.append({
            "id": rel,           # Key point: use the semantic string directly as node ID
            "type": "REL",
            "mentions": int(m),  # Number of (a,b) pairs connected by this relation
        })
        added_rels.add(rel)

    inc_edges = []
    triples_for_prompt = []
    for (a, b), rel in pair2rel.items():
        # a -> rel, rel -> b
        inc_edges.append((a,  rel, "inc:src"))
        inc_edges.append((rel, b,  "inc:tgt"))
        triples_for_prompt.append((a, rel, b))

    return ents, inc_edges, triples_for_prompt



def cooccurrence_edges(nlp, text: str, window_size: int = 0) -> List[Tuple[str,str]]:
    doc = nlp(text)
    sent_ents=[]
    for sent in doc.sents:
        local=[normalize_space(e.text) for e in sent.ents if e.text.strip()]
        if local: sent_ents.append(local)

    edges=set()
    for es in sent_ents:
        for i in range(len(es)):
            for j in range(i+1, len(es)):
                a,b = es[i], es[j]
                if a.lower() != b.lower():
                    edges.add(tuple(sorted((a,b))))

    if window_size > 0:
        for i in range(len(sent_ents)):
            pool=set()
            for j in range(i, min(i+window_size+1, len(sent_ents))):
                pool.update(sent_ents[j])
            pool=list(pool)
            for p in range(len(pool)):
                for q in range(p+1, len(pool)):
                    a,b = pool[p], pool[q]
                    if a.lower() != b.lower():
                        edges.add(tuple(sorted((a,b))))
    return list(edges)

def question_hit_entities(question: str, entities: List[Dict[str,Any]]) -> Set[str]:
    import unicodedata
    ql = unicodedata.normalize("NFC", str(question or "").lower())
    q_tokens = set(re.findall(r"[^\W_]+", ql, flags=re.UNICODE))
    hits = set()
    for e in entities:
        name = e["id"]
        nl = unicodedata.normalize("NFC", str(name or "").lower())
        if not nl:
            continue
        if nl in ql:
            hits.add(name)
            continue
        toks = [t for t in re.findall(r"[^\W_]+", nl, flags=re.UNICODE) if len(t) >= 3]
        if toks and any(t in q_tokens for t in toks):
            hits.add(name)
    return hits

def match_question_entities_sem(embedder, question: str, entities: List[Dict[str,Any]], top_k_sem=6, min_sim=0.35) -> Set[str]:
    if embedder is None or not entities: return set()
    import numpy as np
    try:
        qv = embedder.encode([question], normalize_embeddings=True, role="query")
    except TypeError:
        qv = embedder.encode([question], normalize_embeddings=True)
    qv = np.asarray(qv); qv = qv[0] if qv.ndim==2 and qv.shape[0]==1 else qv.reshape(-1)
    cand = [e["id"] for e in entities]
    try:
        c_vecs = embedder.encode(cand, normalize_embeddings=True, role="passage")
    except TypeError:
        c_vecs = embedder.encode(cand, normalize_embeddings=True)
    c_vecs = np.asarray(c_vecs)
    if c_vecs.ndim == 1: c_vecs = c_vecs.reshape(1,-1)
    sims = np.dot(c_vecs, qv)
    ranked = sorted(zip(cand, sims), key=lambda x: x[1], reverse=True)
    sel = { n for n,s in ranked if s >= min_sim }
    sel |= { n for n,_ in ranked[:top_k_sem] }
    return sel

