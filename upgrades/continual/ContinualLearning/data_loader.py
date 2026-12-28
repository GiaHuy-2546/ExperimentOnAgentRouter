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

BASE_DATA_DIR = Path(__file__).resolve().parents[3] / "data" / "agentrouter_llm_data"

DEFAULT_VIEW_BY_DATASET = {
    "hotpotqa": "graph",
    "newsqa": "full",
    "vimqa": "graph",
    "viquad": "full",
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
    "đúng hay sai",
)
_VI_YES_SET = {"đúng", "có", "yes", "true", "phải", "đúng vậy", "đúng rồi", "chính xác", "vâng", "có phải"}
_VI_NO_SET = {"không", "sai", "no", "false", "không phải", "không đúng", "chưa"}
_EN_YES_NO_PREFIX = (
    "is ", "are ", "was ", "were ", "do ", "does ", "did ",
    "has ", "have ", "had ", "can ", "could ", "will ", "would ",
)


def is_yesno_question(question: str, dataset: str = "") -> bool:
    """Detect yes/no question from wording only (never from gold label)."""
    q_low = (question or "").strip().lower()
    if not q_low:
        return False
    ds = (dataset or "").lower()
    if ds in ("vimqa", "viquad"):
        return any(p in q_low for p in _VI_YES_NO_PATTERNS) or q_low.endswith(("không?", "không", "chưa?", "chưa"))
    return q_low.startswith(_EN_YES_NO_PREFIX) and " or " not in q_low


def normalize_vi_yes_no(answer: str, question: str) -> str:
    if not is_yesno_question(question, "vimqa"):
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


def load_paper_models_dataset(
    dataset_name: str,
    repo_root: Optional[Path] = None,
    split: str = "validation",
    prompts: Sequence[str] = ("raw",),
    include_llms: Optional[Sequence[str]] = None,
    include_qwen9b: bool = False,
    qwen9b_prompt: Optional[str] = None,
    limit: int = 0,
) -> List[Dict[str, Any]]:
    """
    Load locked 4-paper-model answers from `data/llm_answers/paper_models/<split>/<task>/`
    paired with `data/questions/<split>/<task>/{questions,gold}.parquet`.
    Optionally merges `Qwen3.5-9B` from `data/llm_answers/<split>/<task>/large_llm_answers.parquet`.
    """
    import re
    from collections import Counter
    import pandas as pd

    root = Path(repo_root) if repo_root else Path(__file__).resolve().parents[3]
    ds = dataset_name.lower().strip()
    ans_dir = root / "data" / "llm_answers" / "paper_models" / split / ds
    q_dir = root / "data" / "questions" / split / ds

    ans_df = pd.read_parquet(ans_dir / "agent_answers.parquet")
    folds_path = ans_dir / "folds.csv"
    fold_map: Dict[str, int] = {}
    if folds_path.exists():
        fdf = pd.read_csv(folds_path)
        fold_map = dict(zip(fdf["qid"].astype(str), fdf["fold"].astype(int)))

    q_df = pd.read_parquet(q_dir / "questions.parquet")
    g_df = pd.read_parquet(q_dir / "gold.parquet")
    if "fold" in q_df.columns:
        q_df = q_df.drop(columns=["fold"])
    df = q_df.merge(g_df, on="qid")
    wanted = set(ans_df["qid"].astype(str))
    df = df[df["qid"].astype(str).isin(wanted)].sort_values("qid").reset_index(drop=True)
    if limit and limit > 0:
        df = df.iloc[:limit].reset_index(drop=True)

    prompt_set = set(prompts)
    llm_set = set(include_llms) if include_llms is not None else None
    ans_lookup: Dict[str, Dict[str, Tuple[str, int, int]]] = defaultdict(dict)
    for row in ans_df.itertuples(index=False):
        pr = str(row.prompt)
        llm = str(row.llm)
        if pr not in prompt_set:
            continue
        if llm_set is not None and llm not in llm_set:
            continue
        aid = f"BACKBONE::{llm}::AGENT::{pr}"
        pt = int(getattr(row, "tokens_in", 0) or 0)
        ct = int(getattr(row, "tokens_out", 0) or 0)
        ans_lookup[str(row.qid)][aid] = (str(row.answer or ""), pt, ct)

    # Optional Qwen3.5-9B plug-and-play injection
    if include_qwen9b:
        big_path = root / "data" / "llm_answers" / split / ds / "large_llm_answers.parquet"
        if big_path.exists():
            big_df = pd.read_parquet(big_path)
            if qwen9b_prompt is None:
                avail = sorted(big_df["prompt"].astype(str).unique().tolist())
                pick_p = "raw" if "raw" in avail else (avail[0] if avail else "")
            else:
                pick_p = qwen9b_prompt
            for row in big_df[big_df["prompt"].astype(str) == pick_p].itertuples(index=False):
                aid = f"BACKBONE::qwen3p5_9b::AGENT::{pick_p}"
                pt = int(getattr(row, "tokens_in", 0) or 0)
                ct = int(getattr(row, "tokens_out", 0) or 0)
                ans_lookup[str(row.qid)][aid] = (str(row.answer or ""), pt, ct)

    cap_re = re.compile(
        r"\b(?:[A-ZĐÀ-Ỹ][a-zà-ỹ0-9'-]+(?:\s+(?:of|the|in|on|at|for|and|de|van|von|al|[A-ZĐÀ-Ỹ][a-zà-ỹ0-9'-]+)){0,4})\b"
    )
    num_re = re.compile(r"\b\d{4}\b|\b\d+(?:[.,]\d+)?%?\b")
    sent_re = re.compile(r"(?<=[.!?])\s+")

    def _fast_extract(text: str) -> Tuple[List[Dict[str, Any]], List[Tuple[str, str, str]]]:
        sents = [s.strip() for s in sent_re.split(str(text or "")) if s.strip()]
        counts: Counter[str] = Counter()
        types: Dict[str, str] = {}
        sent_ents: List[List[str]] = []
        for s in sents:
            found: List[str] = []
            for m in cap_re.finditer(s):
                nm = " ".join(m.group(0).split())
                if len(nm) >= 2:
                    counts[nm] += 1
                    types.setdefault(nm, "ENT")
                    if nm not in found:
                        found.append(nm)
            for m in num_re.finditer(s):
                nm = m.group(0)
                counts[nm] += 1
                types.setdefault(nm, "DATE" if (len(nm) == 4 and nm.isdigit() and 1000 <= int(nm) <= 2100) else "NUM")
                if nm not in found:
                    found.append(nm)
            if found:
                sent_ents.append(found[:12])
        top = [nm for nm, _ in counts.most_common(120)]
        top_set = set(top)
        ents = [{"id": nm, "type": types.get(nm, "ENT"), "mentions": int(counts[nm])} for nm in top]
        inc: List[Tuple[str, str, str]] = []
        rel_seen: Dict[str, int] = {}
        for g in sent_ents:
            gg = [nm for nm in g if nm in top_set][:8]
            for i in range(len(gg)):
                for j in range(i + 1, min(i + 3, len(gg))):
                    rid = f"cooc:{i}_{j}"
                    rel_seen[rid] = rel_seen.get(rid, 0) + 1
                    inc.append((gg[i], rid, "inc:src"))
                    inc.append((rid, gg[j], "inc:tgt"))
        for rid, cnt in rel_seen.items():
            ents.append({"id": rid, "type": "REL", "mentions": cnt})
        return ents, inc

    items: List[Dict[str, Any]] = []
    for row in df.itertuples(index=False):
        qid = str(row.qid)
        raw_map = ans_lookup.get(qid, {})
        if not raw_map:
            continue
        question = str(row.question or "")
        reading = str(getattr(row, "reading", "") or getattr(row, "context", "") or "")
        context = str(getattr(row, "context", "") or reading)
        gold = str(row.gold or "")
        yn_flag = is_yesno_question(question, ds)
        if ds == "vimqa":
            gold = normalize_vi_yes_no(gold, question)

        ents_raw, inc_raw = _fast_extract(reading)
        g_dict = _build_graph_from_extract({"question": question, "gold": gold, "context": reading}, [ents_raw, inc_raw])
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
                "group": str(getattr(row, "group", qid) or qid),
                "fold": int(fold_map.get(qid, 0)),
                "split": split,
                "question": question,
                "context": context,
                "reading": reading,
                "gold": gold,
                "is_yesno": yn_flag,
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
