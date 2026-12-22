
"""
Load four tasks into a unified list[dict], each sample contains:
    { "id": str, "question": str, "context": str, "answer": Optional[str],
        "orig_idx": int, "row_idx": int }
Supports specifying an absolute row range [start, end) in the original data (0-based,
end can be None to indicate up to the end).
"""
from typing import List, Dict, Any, Optional
from datasets import load_dataset
import json

def _serial_id(split: str, orig_idx: int) -> int:
        s = (split or "").lower()
        if s.startswith("train"):
                return int(orig_idx) + 1           # 1..500 (e.g. you selected the first 500)
        if s.startswith("val") or s.startswith("dev"):
                return int(orig_idx) + 501         # 501..600 (first 100), 601..700 (next 100), slice as needed
        # Other splits (e.g. test) are left unchanged for now; if needed, add offset rules here
        return int(orig_idx) + 1


def _trim(s): return (s or "").strip()

def _first_text(ans) -> str:
        if isinstance(ans, dict) and ans.get("text") and len(ans["text"])>0:
                return str(ans["text"][0]).strip()
        return ""

def _add_orig_idx(ds):
        # Add the original row index before any subsequent filter/select
        return ds.map(lambda ex, idx: {"orig_idx": idx}, with_indices=True)

def _apply_absolute_slice(ds, start: Optional[int], end: Optional[int]):
        """Apply an absolute slice [start, end) on the original split; None means no lower/upper bound."""
        if start is None and end is None:
                return ds
        n = ds.num_rows
        s = 0 if start is None else max(0, min(start, n))
        e = n if end   is None else max(s, min(end, n))
        if s == 0 and e == n:
                return ds
        return ds.select(range(s, e))

def _evidence_sentences(ex) -> List[str]:
        """Gold supporting sentences. Only used to measure how much evidence a reading mode keeps, never shown to a model."""
        sf, ctx = ex.get("supporting_facts") or {}, ex.get("context") or {}
        by_title = {}
        for title, sents in zip(ctx.get("title", []), ctx.get("sentences", [])):
                by_title.setdefault(title, sents if isinstance(sents, list) else [str(sents)])
        out = []
        for title, k in zip(sf.get("title", []), sf.get("sent_id", [])):
                sents = by_title.get(title)
                if sents is not None and int(k) < len(sents):
                        out.append(str(sents[int(k)]).strip())
        return out

def load_data_samples(task: str = "newsqa",
                                            split: str = "validation",
                                            max_samples: int = 500,
                                            start: Optional[int] = None,
                                            end: Optional[int] = None,
                                            apply_filter: bool = True) -> List[Dict[str,Any]]:
        """
        - start/end: absolute row indices based on the original split, half-open interval [start, end)
        - apply_filter: if True, use your original data-cleaning filters for some tasks;
                                        if False, return the selected rows as-is
        """
        task = (task or "").lower()
        out: List[Dict[str,Any]] = []

        if task == "newsqa":
                ds_all = load_dataset(
                        "elsayed2002/newsqa-dataset",
                        data_files={
                                "train": "data/train-00000-of-00001.parquet",
                                "validation": "data/validation-00000-of-00001.parquet",
                        },
                )
                # First tag the "original split" with indices and apply absolute row slicing
                base = _add_orig_idx(ds_all[split])
                base = _apply_absolute_slice(base, start, end)

                # Whether to keep your original filtering (ensure question/context/answers are available)
                if apply_filter:
                        base = base.filter(
                                lambda ex: bool(_trim(ex.get("question",""))) and
                                                     bool(_trim(ex.get("context",""))) and
                                                     isinstance(ex.get("answers"), dict) and
                                                     ex["answers"].get("text") and
                                                     len(ex["answers"]["text"])>0 and
                                                     bool(_trim(str(ex["answers"]["text"][0])))
                        )
                ds = base

                n = min(max_samples, len(ds))
                for i in range(n):
                        ex = ds[i]
                        out.append({
                                "id": str(_serial_id(split, int(ex["orig_idx"]))),
                                "question": _trim(ex["question"]),
                                "context":  _trim(ex["context"]),
                                "answer":   _first_text(ex["answers"]),
                                "orig_idx": int(ex["orig_idx"]),  # original split absolute row index
                                "row_idx":  i,                    # order index in the returned list
                        })
                return out

        if task == "2wiki":
                ds_all = load_dataset("framolfese/2WikiMultihopQA")
                base = _add_orig_idx(ds_all[split])
                base = _apply_absolute_slice(base, start, end)
                ds = base

                n = min(max_samples, len(ds))
                for i in range(n):
                        ex = ds[i]
                        ctx_parts = []
                        for title, sentences in zip(ex["context"]["title"], ex["context"]["sentences"]):
                                ctx_parts.append(f"Title: {title}\n" + " ".join(sentences))
                        out.append({
                                "id": str(_serial_id(split, int(ex["orig_idx"]))),
                                "question": _trim(ex["question"]),
                                "context":  "\n\n".join(ctx_parts) if ctx_parts else "",
                                "answer":   _trim(ex.get("answer","")),
                                "orig_idx": int(ex["orig_idx"]),
                                "row_idx":  i,
                        })
                return out

        if task == "hotpotqa":
                ds_all = load_dataset("hotpotqa/hotpot_qa", "distractor")
                base = _add_orig_idx(ds_all[split])
                base = _apply_absolute_slice(base, start, end)
                ds = base

                n = min(max_samples, len(ds))
                for i in range(n):
                        ex = ds[i]
                        ctx_parts = []
                        for title, sentences in zip(ex["context"]["title"], ex["context"]["sentences"]):
                                ctx_parts.append(f"Title: {title}\n" + " ".join(sentences))
                        out.append({
                                "id": str(_serial_id(split, int(ex["orig_idx"]))),
                                "question": _trim(ex["question"]),
                                "context":  "\n\n".join(ctx_parts) if ctx_parts else "",
                                "answer":   _trim(ex.get("answer","")),
                                "orig_idx": int(ex["orig_idx"]),
                                "row_idx":  i,
                                "qtype":    str(ex.get("type") or ""),
                                "evidence": _evidence_sentences(ex),
                        })
                return out

        if task == "triviaqa":
                ds_all = load_dataset("trivia_qa", "rc")
                base = _add_orig_idx(ds_all[split])
                base = _apply_absolute_slice(base, start, end)
                ds = base
                print("load triviaqa", len(ds))
                n = min(max_samples, len(ds))
                for i in range(n):
                        ex = ds[i]
                        if i == 0:
                                try:
                                        print("[triviaqa] first raw example:")
                                        print(json.dumps(ex, indent=2, ensure_ascii=False))
                                except Exception as e:
                                        print("[triviaqa] first raw example (fallback repr):", ex)
                                        print("json dumps error:", e)

                        # Prefer entity_pages.wiki_context as context
                        ctx_docs = []
                        ep = ex.get("entity_pages", {})
                        wiki_ctx = None
                        if isinstance(ep, dict):
                                wiki_ctx = ep.get("wiki_context") or ep.get("wiki_contexts")
                        if wiki_ctx:
                                if isinstance(wiki_ctx, str):
                                        ctx_docs.append(wiki_ctx)
                                elif isinstance(wiki_ctx, list):
                                        for s in wiki_ctx:
                                                if isinstance(s, str):
                                                        ctx_docs.append(s)
                                                elif s is not None:
                                                        ctx_docs.append(str(s))
                        else:
                                # Fallback to evidence.content if wiki_context is unavailable
                                for doc in ex.get("evidence", []):
                                        if isinstance(doc, dict) and "content" in doc:
                                                ctx_docs.append(str(doc["content"]))

                        context_text = _trim("\n\n".join(ctx_docs))

                        ans = ex.get("answer", {})
                        if isinstance(ans, dict):
                                gold = ans.get("normalized_value", ans.get("value", ""))
                        else:
                                gold = str(ans)
                        out.append({
                                "id": str(_serial_id(split, int(ex["orig_idx"]))),
                                "question": _trim(ex["question"]),
                                "context":  context_text,
                                "answer":   _trim(gold),
                                "orig_idx": int(ex["orig_idx"]),
                                "row_idx":  i,
                        })
                return out

        if task == "vimqa":
                # VIMQA (LREC 2022) — Vietnamese Multi-hop QA (HotpotQA schema, 10 Wiki docs/example)
                # IMPORTANT: raw splits are clustered by yes/no vs span answers, so we deterministically
                # shuffle each split with seed=42 BEFORE applying [start, end) slicing.
                ds_all = load_dataset("nguyenlab/vimqa", "default")
                raw_sp = ds_all[split]
                base = _add_orig_idx(raw_sp).shuffle(seed=42)
                base = _apply_absolute_slice(base, start, end)
                if apply_filter:
                        base = base.filter(
                                lambda ex: bool(_trim(ex.get("question", ""))) and bool(_trim(ex.get("answer", "")))
                        )
                ds = base
                n = min(max_samples, len(ds))
                sp_low = (split or "").lower()
                id_base = 1 if sp_low.startswith("train") else (501 if sp_low.startswith("val") else 601)
                for i in range(n):
                        ex = ds[i]
                        ctx_parts = []
                        ctx_obj = ex.get("context") or {}
                        for title, sentences in zip(ctx_obj.get("title", []), ctx_obj.get("sentences", [])):
                                body = " ".join(sentences) if isinstance(sentences, list) else str(sentences)
                                ctx_parts.append(f"Title: {title}\n{body}")
                        out.append({
                                "id": str(id_base + i),
                                "question": _trim(ex["question"]),
                                "context": "\n\n".join(ctx_parts) if ctx_parts else "",
                                "answer": _trim(ex.get("answer", "")),
                                "orig_idx": int(ex["orig_idx"]),
                                "row_idx": i,
                                "evidence": _evidence_sentences(ex),
                        })
                return out

        if task == "viquad":
                # UIT-ViQuAD 2.0 (COLING 2020 / VLSP 2021) — Vietnamese Direct/Extractive QA
                # IMPORTANT: Official `test` split has hidden answers (answers=None).
                # We filter answerable questions FIRST (`is_impossible == False` & non-empty answer):
                #   - split="train": shuffled filtered official `train`
                #   - split="validation": first half of shuffled unique article `title`s from official `validation`
                #   - split="test": second half of shuffled unique article `title`s from official `validation`
                # This guarantees 100% article-disjoint val/test splits with zero paragraph leakage.
                import random as _rnd

                ds_all = load_dataset("taidng/UIT-ViQuAD2.0")
                sp_low = (split or "").lower()

                def _is_answerable(ex):
                        if ex.get("is_impossible"):
                                return False
                        ans = ex.get("answers")
                        return (
                                bool(_trim(ex.get("question", "")))
                                and bool(_trim(ex.get("context", "")))
                                and isinstance(ans, dict)
                                and bool(ans.get("text"))
                                and bool(_trim(str(ans["text"][0])))
                        )

                if sp_low.startswith("train"):
                        base = _add_orig_idx(ds_all["train"]).filter(_is_answerable).shuffle(seed=42)
                        id_base = 1
                else:
                        val_ans = _add_orig_idx(ds_all["validation"]).filter(_is_answerable)
                        titles = sorted({str(t) for t in val_ans["title"]})
                        rng = _rnd.Random(42)
                        rng.shuffle(titles)
                        mid = len(titles) // 2
                        allowed = set(titles[:mid]) if sp_low.startswith("val") else set(titles[mid:])
                        base = val_ans.filter(lambda ex: str(ex["title"]) in allowed).shuffle(seed=42)
                        id_base = 501 if sp_low.startswith("val") else 601

                base = _apply_absolute_slice(base, start, end)
                ds = base
                n = min(max_samples, len(ds))
                for i in range(n):
                        ex = ds[i]
                        title = _trim(ex.get("title", ""))
                        ctx_raw = _trim(ex.get("context", ""))
                        ctx_full = f"Title: {title}\n{ctx_raw}" if title else ctx_raw
                        out.append({
                                "id": str(id_base + i),
                                "question": _trim(ex["question"]),
                                "context": ctx_full,
                                "answer": _first_text(ex["answers"]),
                                "orig_idx": int(ex["orig_idx"]),
                                "row_idx": i,
                        })
                return out

        raise ValueError(f"Unknown task: {task}")
