# -*- coding: utf-8 -*-
"""
What the agents get to read.

The released code keeps the first and last half of a passage and drops the middle (`cut`). On questions
that come with many paragraphs this throws evidence away, so three other reading modes are compared:

  - tfidf : paragraphs ranked by TF-IDF similarity to the question
  - graph : the same TF-IDF scores spread over a paragraph graph with Personalized PageRank. Two paragraphs
            are linked when one names the title of the other, or when both contain the same multi-word name
  - full  : every paragraph, in the original order

`tfidf` and `graph` get the same character budget as `cut`, so they are compared at equal length.
Nothing here calls an LLM or looks at a gold label.
"""
import re
from typing import Dict, List, Sequence, Tuple

import numpy as np

from .text_utils import normalize_space

READING_MODES = ("cut", "tfidf", "graph", "full")
FULL_CAP_CHARS = 12000          # only a safety cap: it keeps the longest passages inside the model context
_PARA_SPLIT_RE = re.compile(r"\n\s*\n(?=Title: )")
_TITLE_RE = re.compile(r"^Title:\s*([^\n]*)")


def split_paragraphs(context: str) -> Tuple[List[str], List[str]]:
    """Split a loader context ('Title: X\\nbody' blocks) into (titles, paragraphs). One block if there is no title."""
    blocks = [b for b in _PARA_SPLIT_RE.split(str(context or "").strip()) if b.strip()]
    titles, paras = [], []
    for b in blocks:
        m = _TITLE_RE.match(b.strip())
        titles.append(normalize_space(m.group(1)) if m else "")
        paras.append(normalize_space(b))
    return titles, paras


def _base_title(title: str) -> str:
    return re.sub(r"\s*\(.*?\)", "", title or "").strip()


def multiword_names(text: str) -> List[str]:
    """Runs of two or more capitalised words. Works for English and for Vietnamese."""
    out: List[str] = []
    cur: List[str] = []

    def flush():
        if len(cur) > 1:
            out.append(" ".join(cur))
        cur.clear()

    for w in text.split() + ["."]:
        c = w.strip("()[]\"'“”‘’,;:")
        if c and c[0].isupper():
            cur.append(c.rstrip("."))
        else:
            flush()
        if cur and w[-1] in ".,;:)":
            flush()
    return out


def rank_paragraphs(question: str, titles: Sequence[str], paras: Sequence[str]) -> Dict[str, List[int]]:
    """Return the paragraph order for `tfidf`, for `tfidf_inq` (keywords + the title bonus of `graph`, no graph) and for `graph`."""
    n = len(paras)
    if n <= 1:
        return {m: list(range(n)) for m in ("tfidf", "tfidf_inq", "graph")}
    from sklearn.feature_extraction.text import TfidfVectorizer

    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit(list(paras) + [question])
    sim = (vec.transform([question]) @ vec.transform(paras).T).toarray()[0]

    low = [p.lower() for p in paras]
    names = [set(multiword_names(p)) for p in paras]
    bases = [_base_title(t) for t in titles]
    adj = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i != j and len(bases[j]) > 3 and bases[j].lower() in low[i]:
                adj[i, j] += 1.0
                adj[j, i] += 1.0
            if i < j:
                shared = 0.3 * min(len(names[i] & names[j]), 3)
                adj[i, j] += shared
                adj[j, i] += shared

    in_question = np.array([1.0 if len(b) > 3 and b.lower() in question.lower() else 0.0 for b in bases])
    seed = sim / (sim.max() + 1e-9) + in_question
    keyword_order = np.argsort(-seed).tolist()
    seed = seed / (seed.sum() + 1e-9)
    trans = adj / np.maximum(adj.sum(1, keepdims=True), 1e-9)
    score = seed.copy()
    for _ in range(20):
        score = 0.5 * seed + 0.5 * (trans.T @ score)
    return {"tfidf": np.argsort(-sim).tolist(), "tfidf_inq": keyword_order, "graph": np.argsort(-score).tolist()}


def pack(order: Sequence[int], paras: Sequence[str], budget: int) -> str:
    """Take paragraphs in ranked order until the character budget is full."""
    out, used = [], 0
    for i in order:
        if used + len(paras[i]) + 1 > budget:
            if budget - used > 200:
                out.append(paras[i][: budget - used])
            break
        out.append(paras[i])
        used += len(paras[i]) + 1
    return "\n\n".join(out)


def cut_head_tail(context: str, budget: int) -> str:
    """The reading used by the released code (`io_utils.truncate`)."""
    s = normalize_space(context)
    if len(s) <= budget:
        return s
    return s[: budget // 2] + "\n...\n" + s[-(budget // 2):]


def build_views(question: str, context: str, budget: int, modes: Sequence[str] = READING_MODES) -> Dict[str, str]:
    """Build every requested reading of one question."""
    titles, paras = split_paragraphs(context)
    order = rank_paragraphs(question, titles, paras) if {"tfidf", "tfidf_inq", "graph"} & set(modes) else {}
    views: Dict[str, str] = {}
    for m in modes:
        if m == "cut":
            views[m] = cut_head_tail(context, budget)
        elif m == "full":
            views[m] = "\n\n".join(paras)[:FULL_CAP_CHARS]
        elif m in order:
            views[m] = pack(order[m], paras, budget)
        else:
            raise ValueError(f"Unknown reading mode: {m}")
    return views


def evidence_kept(view: str, evidence: Sequence[str]):
    """True if every gold evidence sentence is still in the text. None when the dataset has no evidence labels."""
    if not evidence:
        return None
    v = normalize_space(view)
    return all(normalize_space(s) in v for s in evidence)
