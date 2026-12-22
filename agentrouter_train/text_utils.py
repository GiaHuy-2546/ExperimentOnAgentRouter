# -*- coding: utf-8 -*-
import re
import unicodedata
from collections import Counter

try:
    import regex as _uregex
except ImportError:
    _uregex = None


def normalize_space(s: str) -> str:
    return re.sub(r"\s+", " ", str(s or "").strip())


def canon_for_match(s: str) -> str:
    r"""
    Unicode-safe canonicalizer:
    - Identical to `[^a-z0-9 ]` on ASCII English (preserves Baseline metrics 100%)
    - Preserves Vietnamese diacritics and all Unicode letters/digits (`\p{L}\p{N}`).
    """
    s = unicodedata.normalize("NFC", normalize_space(s).lower())
    if _uregex is not None:
        s = _uregex.sub(r"[^\p{L}\p{N}\s]", "", s)
    else:
        s = "".join(
            ch for ch in s
            if ch.isspace() or unicodedata.category(ch)[0] in ("L", "N")
        )
    return normalize_space(s)


def exact_match(pred: str, gold: str) -> int:
    return int(canon_for_match(pred) == canon_for_match(gold))


def f1_score(pred: str, gold: str) -> float:
    ps = canon_for_match(pred).split()
    gs = canon_for_match(gold).split()
    if len(ps) == 0 and len(gs) == 0:
        return 1.0
    if len(ps) == 0 or len(gs) == 0:
        return 0.0
    common = Counter(ps) & Counter(gs)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(ps)
    recall = num_same / len(gs)
    return 2 * precision * recall / (precision + recall + 1e-9)
