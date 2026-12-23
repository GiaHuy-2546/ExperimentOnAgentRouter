# -*- coding: utf-8 -*-
"""
Unified Multi-Dataset Loader for `data/agentrouter_llm_data/` (4 datasets, 2,608 questions):
  - HotpotQA (700q, EN, multi-hop)
  - NewsQA   (510q, EN, single-passage)
  - ViMQA    (698q, VI, multi-hop, includes 5th model `vylinh_3b`!)
  - ViQuAD   (700q, VI, single-passage)

Handles:
  - Building lightweight graph dicts from `extract.json` + lexical q_ref matching
  - Extracting Track #3 `kg_abstract` motifs & entity-types (EN + VI)
  - Vietnamese yes/no normalization for ViMQA (per README_agentrouter_llm_data.md)
  - Group-aware train/test splitting (prevents passage leakage on NewsQA & ViQuAD)
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ContinualLearning.reward import canon_for_match, exact_match, f1_score
from kg_abstract import extract_motifs_and_types

BASE_DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "agentrouter_llm_data"

DEFAULT_VIEW_BY_DATASET = {
    "hotpotqa": "graph",
    "newsqa": "cut",
    "vimqa": "graph",
    "viquad": "cut",
}

_VI_YES_NO_PATTERNS = (
    "phải không",
    "đúng không",
    "có phải",
    "có đúng",
    "có cùng",
    "cùng thuộc",
    "có thuộc",
    "hay không",
)
_VI_YES_SET = {"đúng", "có", "yes", "true", "phải", "đúng vậy", "chính xác"}
_VI_NO_SET = {"không", "sai", "no", "false", "không phải", "không đúng"}


def normalize_vi_yes_no(answer: str, question: str) -> str:
    q_low = (question or "").lower()
    if not any(p in q_low for p in _VI_YES_NO_PATTERNS):
        return answer
    key = canon_for_match(answer)
    if not key:
        return answer
    if key in _VI_YES_SET or key.startswith(("đúng ", "có ")):
        return "đúng"
    if key in _VI_NO_SET or key.startswith(("không ", "sai ")):
        return "không"
    return answer


def _build_graph_from_extract(q_rec: Dict[str, Any], ext: Any) -> Dict[str, Any]:
    """Convert `(question_record, extract_entry)` into the standard graph dict for `kg_abstract`."""
    question = str(q_rec.get("question", "") or "")
    q_low = question.lower()

    ents_raw = ext[0] if (isinstance(ext, list) and len(ext) >= 1) else []
    inc_raw = ext[1] if (isinstance(ext, list) and len(ext) >= 2) else []

    entities = [
        {"id": str(e.get("id", "")), "type": str(e.get("type", "ENT")), "mentions": int(e.get("mentions", 1))}
        for e in ents_raw
        if e.get("id")
    ]
    edges = [
        {"source": str(ed[0]), "target": str(ed[1]), "rel": str(ed[2])}
        for ed in inc_raw
        if isinstance(ed, (list, tuple)) and len(ed) >= 3
    ]

    # Lexical q_ref hits
    qhits = []
    for e in entities:
        if e["type"] == "REL":
            continue
        eid = e["id"]
        if len(eid) >= 2 and eid.lower() in q_low:
            qhits.append(eid)

    return {
        "question": question,
        "answer": q_rec.get("gold", ""),
        "context": q_rec.get("context", ""),
        "entities": entities,
        "edges": edges,
        "question_linked_entities": qhits,
    }


def load_dataset(
    dataset_name: str,
    view: Optional[str] = None,
    include_reason: bool = False,
    include_extra_llms: bool = False,
    base_dir: Path = BASE_DATA_DIR,
) -> List[Dict[str, Any]]:
    """
    Load a dataset from `data/agentrouter_llm_data/`.
    Returns list of standardized item dicts ready for `ContinualLearning` experiments.
    """
    ds = dataset_name.lower().strip()
    target_view = view or DEFAULT_VIEW_BY_DATASET.get(ds, "cut")

    questions = json.load(open(base_dir / ds / "questions.json", "r", encoding="utf-8"))
    extracts = json.load(open(base_dir / ds / "extract.json", "r", encoding="utf-8"))

    # Load answers indexed by qid -> {agent_id: (ans, pt, ct)}
    ans_by_qid: Dict[str, Dict[str, Tuple[str, int, int]]] = defaultdict(dict)
    allowed_kinds = {"direct", "reason"} if include_reason else {"direct"}
    base_llms = {"qwen2p5_3b", "llama3p2_3b", "phi3p5_mini", "gemma2_2b"}

    with open(base_dir / "answers" / f"{ds}.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get("kind") not in allowed_kinds:
                continue
            if r.get("view") != target_view:
                continue
            llm = str(r.get("llm", ""))
            if not include_extra_llms and llm not in base_llms:
                continue
            st = str(r.get("set", "raw"))
            aid = f"BACKBONE::{llm}::AGENT::{st}"
            ans_by_qid[str(r["qid"])][aid] = (
                str(r.get("ans", "") or ""),
                int(r.get("pt", 0) or 0),
                int(r.get("ct", 0) or 0),
            )

    items: List[Dict[str, Any]] = []
    for q_rec in questions:
        qid = str(q_rec["qid"])
        raw_map = ans_by_qid.get(qid, {})
        if not raw_map:
            continue
        question = str(q_rec.get("question", "") or "")
        gold = str(q_rec.get("gold", "") or "")
        if ds == "vimqa":
            gold = normalize_vi_yes_no(gold, question)

        g_dict = _build_graph_from_extract(q_rec, extracts.get(qid, []))
        motifs = extract_motifs_and_types(g_dict)
        ent_names = [e["id"] for e in g_dict["entities"] if e["type"] != "REL"]

        answers: Dict[str, str] = {}
        tokens: Dict[str, int] = {}
        f1_map: Dict[str, float] = {}
        em_map: Dict[str, int] = {}

        for aid, (ans_txt, pt, ct) in raw_map.items():
            norm_ans = normalize_vi_yes_no(ans_txt, question) if ds == "vimqa" else ans_txt
            answers[aid] = norm_ans
            tokens[aid] = pt + ct
            f1_map[aid] = f1_score(norm_ans, gold)
            em_map[aid] = exact_match(norm_ans, gold)

        items.append(
            {
                "dataset": ds,
                "qid": qid,
                "group": str(q_rec.get("group") or qid),
                "split": str(q_rec.get("split", "")),
                "question": question,
                "context": str(q_rec.get("context", "") or ""),
                "gold": gold,
                "entity_names": ent_names,
                "motifs": motifs,
                "answers": answers,
                "tokens": tokens,
                "f1": f1_map,
                "em": em_map,
            }
        )
    return items


def group_aware_split(
    items: Sequence[Dict[str, Any]],
    train_ratio: float = 0.65,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Split items into (train, test) by `group` so passages never leak across splits."""
    by_group: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for it in items:
        by_group[it["group"]].append(it)
    groups = sorted(by_group.keys())
    rng = random.Random(seed)
    rng.shuffle(groups)

    target_train = int(len(items) * train_ratio)
    train, test = [], []
    for g in groups:
        if len(train) < target_train:
            train.extend(by_group[g])
        else:
            test.extend(by_group[g])
    return train, test
