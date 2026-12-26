# -*- coding: utf-8 -*-
"""
Vietnamese Entity & Relation Extractor (pure PyTorch GPU, zero Java dependency):
  - Entities: NlpHUST/ner-vietnamese-electra-base (PER/LOC/ORG/MISC)
              + Vietnamese DATE / NUMBER regex
              + Wikipedia paragraph Title anchors ("Title: ...")
  - Relations: Stanza Vietnamese UD dependency parser (`stanza` `vi`, GPU)
               with clean automatic fallback to in-sentence & title-anchor co-occurrence.
Returns the exact same `(ents_raw, inc_edges, triples_for_prompt)` tuple as spaCy extraction.
"""
import re
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

import torch

from .utils import normalize_space

# Vietnamese temporal & numeric patterns
_VI_DATE_RE = re.compile(
    r"(?:ngày\s+\d{1,2}\s+tháng\s+\d{1,2}\s+năm\s+\d{3,4}"
    r"|tháng\s+\d{1,2}\s+năm\s+\d{3,4}"
    r"|năm\s+\d{3,4}"
    r"|\b\d{1,2}/\d{1,2}/\d{2,4}\b"
    r"|thế\s+kỷ\s+(?:[IVX]+|\d{1,2}))",
    flags=re.IGNORECASE,
)
_VI_NUM_RE = re.compile(
    r"(?:\b\d+(?:[.,]\d+)?\s*(?:%|triệu|tỷ|nghìn|ngàn|km|m|kg|USD|đồng|tuổi|lần|người)\b"
    r"|thứ\s+(?:nhất|hai|ba|tư|năm|sáu|bảy|tám|chín|mười|\d+))",
    flags=re.IGNORECASE,
)
_TITLE_LINE_RE = re.compile(r"^Title:\s*(.+)$", flags=re.MULTILINE)
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")

_NER_LABEL_MAP = {
    "PERSON": "PERSON",
    "PER": "PERSON",
    "LOCATION": "LOC",
    "LOC": "LOC",
    "ORGANIZATION": "ORG",
    "ORG": "ORG",
    "MISCELLANEOUS": "MISC",
    "MISC": "MISC",
}


class VietnameseKGExtractor:
    """
    GPU-accelerated Vietnamese NER + optional Stanza dependency relation extractor.
    """

    def __init__(
        self,
        ner_model: str = "NlpHUST/ner-vietnamese-electra-base",
        use_stanza: bool = True,
        device: Optional[str] = None,
        batch_size: int = 16,
    ):
        from transformers import AutoModelForTokenClassification, AutoTokenizer, pipeline

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        pipe_dev = 0 if device.startswith("cuda") else -1

        tok = AutoTokenizer.from_pretrained(ner_model)
        mdl = AutoModelForTokenClassification.from_pretrained(ner_model)
        self.ner_pipe = pipeline(
            "token-classification",
            model=mdl,
            tokenizer=tok,
            aggregation_strategy="simple",
            device=pipe_dev,
            batch_size=batch_size,
        )
        print(f"[ViExtract] Loaded NER model: {ner_model} on {device}")

        self.stanza_nlp = None
        self._wanted: Optional[List[str]] = None      # set while sentences are being collected for a batch parse
        self._parsed: Dict[str, Any] = {}
        if use_stanza:
            try:
                import stanza

                stanza.download("vi", processors="tokenize,pos,depparse", verbose=False)
                self.stanza_nlp = stanza.Pipeline(
                    lang="vi",
                    # depparse requires a lemma processor, but `vi` ships no lemma model: use identity.
                    processors="tokenize,pos,lemma,depparse",
                    lemma_use_identity=True,
                    use_gpu=device.startswith("cuda"),
                    verbose=False,
                )
                print(f"[ViExtract] Loaded Stanza Vietnamese dependency parser on {device}")
            except Exception as e:
                print(f"[ViExtract][Warn] Stanza unavailable ({e}); falling back to sentence/title co-occurrence relations.")
                self.stanza_nlp = None

    @staticmethod
    def _chunk_text(text: str, max_words: int = 220) -> List[str]:
        """Split long contexts into sentence-aligned chunks safe for 512-token ELECTRA."""
        sents = [s.strip() for s in _SENT_SPLIT_RE.split(text) if s.strip()]
        chunks: List[str] = []
        cur: List[str] = []
        cur_w = 0
        for s in sents:
            w = len(s.split())
            if cur and cur_w + w > max_words:
                chunks.append(" ".join(cur))
                cur, cur_w = [], 0
            if w > max_words:
                words = s.split()
                for i in range(0, len(words), max_words):
                    chunks.append(" ".join(words[i : i + max_words]))
            else:
                cur.append(s)
                cur_w += w
        if cur:
            chunks.append(" ".join(cur))
        return chunks or ([text[:1500]] if text else [])

    def _extract_regex_and_titles(self, text: str) -> List[Tuple[str, str]]:
        out: List[Tuple[str, str]] = []
        for m in _TITLE_LINE_RE.finditer(text):
            t = normalize_space(m.group(1))
            if t and len(t) <= 120:
                out.append((t, "TITLE"))
        for m in _VI_DATE_RE.finditer(text):
            d = normalize_space(m.group(0))
            if d:
                out.append((d, "DATE"))
        for m in _VI_NUM_RE.finditer(text):
            n = normalize_space(m.group(0))
            if n:
                out.append((n, "CARDINAL"))
        return out

    def extract_batch(
        self, texts: List[str], max_entities: int = 800
    ) -> List[Tuple[List[Dict[str, Any]], List[Tuple[str, str, str]], List[Tuple[str, str, str]]]]:
        """
        Batch-extract `(ents_raw, inc_edges, triples_for_prompt)` for a list of Vietnamese contexts.
        """
        # 1) Flatten chunks across all texts for fast batched GPU NER
        flat_chunks: List[str] = []
        chunk_owner: List[int] = []
        for idx, txt in enumerate(texts):
            chunks = self._chunk_text(txt or "")
            for ch in chunks:
                flat_chunks.append(ch)
                chunk_owner.append(idx)

        ner_results_by_doc: List[List[Tuple[str, str]]] = [[] for _ in range(len(texts))]
        if flat_chunks:
            try:
                preds = self.ner_pipe(flat_chunks)
            except Exception:
                preds = []
                for ch in flat_chunks:
                    try:
                        preds.append(self.ner_pipe(ch))
                    except Exception:
                        preds.append([])
            for owner_idx, ent_list in zip(chunk_owner, preds):
                if not isinstance(ent_list, list):
                    continue
                for item in ent_list:
                    word = normalize_space(str(item.get("word", "")).replace("##", ""))
                    if len(word) < 2:
                        continue
                    raw_lbl = str(item.get("entity_group", item.get("entity", "MISC"))).upper()
                    raw_lbl = re.sub(r"^[BI]-", "", raw_lbl)
                    lbl = _NER_LABEL_MAP.get(raw_lbl, "MISC")
                    ner_results_by_doc[owner_idx].append((word, lbl))

        def build_all():
            return [self._build_doc_triples(txt or "", ner_results_by_doc[idx], max_entities=max_entities) for idx, txt in enumerate(texts)]

        if self.stanza_nlp is not None:
            # First pass: only note which sentences need a parse. They are then parsed together, which keeps the GPU busy.
            self._wanted = []
            build_all()
            wanted, self._wanted = list(dict.fromkeys(self._wanted)), None
            self._parsed = self._parse_many(wanted)
        return build_all()

    def _parse_many(self, sentences: List[str], size: int = 400) -> Dict[str, Any]:
        import stanza

        out: Dict[str, Any] = {}
        for k in range(0, len(sentences), size):
            part = sentences[k : k + size]
            try:
                docs = self.stanza_nlp([stanza.Document([], text=s) for s in part])
            except Exception as e:
                print(f"[ViExtract][Warn] batch parse failed ({type(e).__name__}: {e}), parsing one by one")
                continue
            for s, doc in zip(part, docs):
                words = doc.sentences[0].words if doc.sentences else None
                out[s] = (words, {w.id: w for w in words}) if words else None
        return out

    def _parse_stanza_sentence(self, sent_text: str):
        """Parse a Vietnamese sentence ONCE with Stanza and return (words, id2w) or None."""
        if self.stanza_nlp is None or len(sent_text) > 600:
            return None
        if self._wanted is not None:
            self._wanted.append(sent_text)
            return None
        if sent_text in self._parsed:
            return self._parsed[sent_text]
        try:
            doc = self.stanza_nlp(sent_text)
            if not doc.sentences:
                return None
            words = doc.sentences[0].words
            return words, {w.id: w for w in words}
        except Exception:
            return None

    @staticmethod
    def _rel_from_parsed(parsed, a: str, b: str) -> str:
        if parsed is None:
            return "dep:cooccur"
        words, id2w = parsed
        a_toks = set(a.lower().split())
        b_toks = set(b.lower().split())
        a_ids = {w.id for w in words if w.text.lower() in a_toks}
        b_ids = {w.id for w in words if w.text.lower() in b_toks}
        if not a_ids and not b_ids:
            return "dep:cooccur"

        def ancestors(wid_set):
            anc = set()
            for wid in wid_set:
                cur = wid
                steps = 0
                while cur in id2w and cur != 0 and steps < 20:
                    anc.add(cur)
                    cur = id2w[cur].head
                    steps += 1
            return anc

        cand_ids = ancestors(a_ids) | ancestors(b_ids)
        verbs, deps = [], []
        for wid in cand_ids:
            w = id2w.get(wid)
            if not w:
                continue
            if w.upos == "VERB":
                lem = normalize_space(getattr(w, "lemma", None) or w.text).lower()
                if lem:
                    verbs.append(f"verb:{lem}")
            if w.deprel in ("obl", "nmod", "nsubj", "obj", "conj", "appos", "case"):
                deps.append(f"dep:{w.deprel}")
        if verbs:
            return verbs[0]
        if deps:
            return deps[0]
        return "dep:cooccur"

    def _build_doc_triples(
        self,
        text: str,
        ner_spans: List[Tuple[str, str]],
        max_entities: int = 800,
    ) -> Tuple[List[Dict[str, Any]], List[Tuple[str, str, str]], List[Tuple[str, str, str]]]:
        ents: List[Dict[str, Any]] = []
        seen_ent: Dict[str, int] = {}

        all_mentions = list(ner_spans) + self._extract_regex_and_titles(text)
        for name, etype in all_mentions:
            name = normalize_space(name)
            if not name or len(name) < 2:
                continue
            key = name.lower()
            if key not in seen_ent:
                if len(seen_ent) >= max_entities:
                    continue
                seen_ent[key] = len(ents)
                ents.append({"id": name, "type": etype, "mentions": 1})
            else:
                ents[seen_ent[key]]["mentions"] += 1
                # Prefer specific NER type over generic MISC/TITLE if seen before
                if ents[seen_ent[key]]["type"] in ("MISC", "ENT") and etype not in ("MISC", "ENT"):
                    ents[seen_ent[key]]["type"] = etype

        real_names = [e["id"] for e in ents]
        pair2rel: Dict[Tuple[str, str], str] = {}

        # Paragraph-level Title -> entity anchor links + sentence-level entity pairs
        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
        if not paragraphs:
            paragraphs = [text]

        # Run Stanza ONCE per eligible sentence (max 8 sentences per doc -> ~0.15s/doc on T4)
        stanza_budget = 8 if self.stanza_nlp is not None else 0

        for para in paragraphs:
            m_title = _TITLE_LINE_RE.match(para)
            para_title = normalize_space(m_title.group(1)) if m_title else None
            if para_title and para_title.lower() not in seen_ent:
                para_title = None
            elif para_title:
                para_title = ents[seen_ent[para_title.lower()]]["id"]

            sents = [s.strip() for s in _SENT_SPLIT_RE.split(para) if s.strip()]
            for sent in sents:
                s_low = sent.lower()
                present = []
                for nm in real_names:
                    pos = s_low.find(nm.lower())
                    if pos >= 0:
                        present.append((pos, nm))
                present.sort(key=lambda x: x[0])
                s_ents = [nm for _, nm in present[:14]]

                if para_title:
                    for nm in s_ents:
                        if nm.lower() != para_title.lower() and (para_title, nm) not in pair2rel:
                            pair2rel[(para_title, nm)] = "title:mentions"

                if len(s_ents) < 2:
                    continue

                parsed = None
                if stanza_budget > 0:
                    stanza_budget -= 1
                    parsed = self._parse_stanza_sentence(sent)

                for i in range(len(s_ents)):
                    for j in range(i + 1, len(s_ents)):
                        a, b = s_ents[i], s_ents[j]
                        if a.lower() == b.lower() or (a, b) in pair2rel:
                            continue
                        if parsed is not None and (j - i) <= 3:
                            rel = self._rel_from_parsed(parsed, a, b)
                        else:
                            rel = "dep:cooccur"
                        pair2rel[(a, b)] = rel

        # Materialize relation nodes (edge-as-node) identical to English spaCy pipeline
        rel_mentions: Dict[str, int] = defaultdict(int)
        for (_, _), rel in pair2rel.items():
            rel_mentions[rel] += 1

        for rel, m in rel_mentions.items():
            ents.append({"id": rel, "type": "REL", "mentions": int(m)})

        inc_edges: List[Tuple[str, str, str]] = []
        triples_for_prompt: List[Tuple[str, str, str]] = []
        for (a, b), rel in pair2rel.items():
            inc_edges.append((a, rel, "inc:src"))
            inc_edges.append((rel, b, "inc:tgt"))
            triples_for_prompt.append((a, rel, b))

        return ents, inc_edges, triples_for_prompt
