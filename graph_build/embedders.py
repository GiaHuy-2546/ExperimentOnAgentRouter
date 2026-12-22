# -*- coding: utf-8 -*-
from typing import Dict, List, Optional
import threading
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel


class HFBertEmbedder:
    """
    Unified HuggingFace text embedder supporting:
      - `bert-base-uncased` (Baseline)
      - `intfloat/multilingual-e5-base` (auto `"query: "` / `"passage: "` prefixing)
      - `BAAI/bge-m3` or other HF sentence encoders
    Includes an in-memory cache so repeated texts (e.g. 24 agent descriptions across 700 graphs)
    are encoded only once.
    """

    def __init__(
        self,
        model_name: str = "bert-base-uncased",
        pooling: str = "mean",  # "mean" | "cls" | "first_last_avg"
        max_length: int = 256,
        batch_size: int = 64,
        device: Optional[str] = None,
        use_cache: bool = True,
    ):
        self.model_name = model_name
        self.is_e5 = "e5" in (model_name or "").lower()
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(
            model_name,
            output_hidden_states=(pooling == "first_last_avg"),
        )
        self.model.eval()
        if device is None or device == "auto":
            if torch.cuda.is_available():
                device = "cuda"
            elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        self.device = device
        self.model.to(self.device)
        self.pooling = pooling
        self.max_length = max_length
        self.batch_size = batch_size
        self.use_cache = bool(use_cache)
        self.cache_limit = 100000
        self._cache: Dict[str, np.ndarray] = {}
        self._lock = threading.Lock()

    def _format_text(self, text: str, role: str = "") -> str:
        t = str(text or "").strip()
        if not self.is_e5:
            return t
        if role == "query":
            return t if t.startswith("query: ") else f"query: {t}"
        if role == "passage":
            return t if t.startswith("passage: ") else f"passage: {t}"
        return t

    @torch.inference_mode()
    def encode(
        self,
        texts: List[str],
        normalize_embeddings: bool = True,
        role: str = "",
    ) -> np.ndarray:
        if isinstance(texts, str):
            texts = [texts]
        if not texts:
            return np.zeros((0, 768), dtype=np.float32)

        formatted = [self._format_text(t, role=role) for t in texts]
        with self._lock:
            if not self.use_cache:
                return self._encode_uncached(formatted, normalize_embeddings=normalize_embeddings)

            missing_texts: List[str] = []
            missing_set = set()
            for ft in formatted:
                ck = f"{int(normalize_embeddings)}::{ft}"
                if ck not in self._cache and ft not in missing_set:
                    missing_set.add(ft)
                    missing_texts.append(ft)

            if missing_texts:
                vecs = self._encode_uncached(missing_texts, normalize_embeddings=normalize_embeddings)
                if len(self._cache) + len(missing_texts) > self.cache_limit:
                    # Start over with what this call needs. Clearing afterwards would drop texts used a few lines below.
                    keep = {f"{int(normalize_embeddings)}::{ft}" for ft in formatted}
                    self._cache = {k: v for k, v in self._cache.items() if k in keep}
                for ft, v in zip(missing_texts, vecs):
                    ck = f"{int(normalize_embeddings)}::{ft}"
                    self._cache[ck] = v

            return np.stack(
                [self._cache[f"{int(normalize_embeddings)}::{ft}"] for ft in formatted],
                axis=0,
            )

    @torch.inference_mode()
    def _encode_uncached(self, texts: List[str], normalize_embeddings: bool = True) -> np.ndarray:
        out = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            tok = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            tok = {k: v.to(self.device) for k, v in tok.items()}
            outp = self.model(**tok)
            if self.pooling == "cls":
                emb = (
                    outp.pooler_output
                    if getattr(outp, "pooler_output", None) is not None
                    else outp.last_hidden_state[:, 0, :]
                )
            elif self.pooling == "first_last_avg":
                hs = outp.hidden_states
                mask = tok["attention_mask"].unsqueeze(-1).float()
                first = (hs[1] * mask).sum(dim=1) / (mask.sum(dim=1) + 1e-9)
                last = (hs[-1] * mask).sum(dim=1) / (mask.sum(dim=1) + 1e-9)
                emb = 0.5 * (first + last)
            else:
                mask = tok["attention_mask"].unsqueeze(-1).float()
                seq = outp.last_hidden_state
                emb = (seq * mask).sum(dim=1) / (mask.sum(dim=1) + 1e-9)
            if normalize_embeddings:
                emb = torch.nn.functional.normalize(emb, p=2, dim=1)
            out.append(emb.detach().cpu().numpy())
        return np.concatenate(out, axis=0)
