"""Context similarity between an EN span and a KO span.

Lexical overlap catches shared anchors (Latin names, digits); a multilingual sentence embedding of
a ±N-character window catches meaning across languages ("operating profit" ↔ "영업이익").
The embedding backend is optional: without it, the aligner uses lexical similarity only.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from numguard.align.aligner import lexical_sim, window
from numguard.parse.types import Span

DEFAULT_MODEL = "intfloat/multilingual-e5-small"


class Encoder(Protocol):
    def encode(self, texts: list[str]) -> np.ndarray: ...


class STEncoder:
    """sentence-transformers backend with an on-disk cache keyed by text hash."""

    def __init__(
        self, model_name: str = DEFAULT_MODEL, cache_dir: Path | None = None, device: str | None = None
    ):
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self._model: Any = SentenceTransformer(model_name, device=device)
        self.cache_dir = cache_dir
        self._mem: dict[str, np.ndarray] = {}
        if cache_dir:
            cache_dir.mkdir(parents=True, exist_ok=True)

    def _key(self, t: str) -> str:
        return hashlib.sha1(f"{self.model_name}|{t}".encode()).hexdigest()

    def encode(self, texts: list[str]) -> np.ndarray:
        keys = [self._key(t) for t in texts]
        missing = [i for i, k in enumerate(keys) if k not in self._mem]
        if missing:
            vecs = self._model.encode(
                [f"query: {texts[i]}" for i in missing], batch_size=128, normalize_embeddings=True
            )
            for i, v in zip(missing, vecs, strict=True):
                self._mem[keys[i]] = np.asarray(v, dtype=np.float32)
        return np.stack([self._mem[k] for k in keys]) if keys else np.zeros((0, 1), dtype=np.float32)


def span_windows(text: str, spans: Sequence[Span], n_chars: int = 60) -> list[str]:
    return [window(text, s.start, s.end, n_chars) for s in spans]


class ContextScorer:
    """Callable used by :func:`numguard.align.aligner.align` as ``context_sim``."""

    def __init__(self, ko_text: str, en_text: str, encoder: Encoder | None = None, w_embed: float = 0.5):
        self.ko_text = ko_text
        self.en_text = en_text
        self.encoder = encoder
        self.w_embed = w_embed if encoder is not None else 0.0

    def __call__(self, en_spans: Sequence[Span], ko_spans: Sequence[Span]) -> np.ndarray:
        ew = span_windows(self.en_text, en_spans)
        kw = span_windows(self.ko_text, ko_spans)
        lex = np.array([[lexical_sim(a, b) for b in kw] for a in ew], dtype=float).reshape(len(ew), len(kw))
        if self.encoder is None or not ew or not kw:
            return lex
        ee = self.encoder.encode(ew)
        ke = self.encoder.encode(kw)
        emb = np.clip(ee @ ke.T, 0.0, 1.0)
        out: np.ndarray = (1 - self.w_embed) * lex + self.w_embed * emb
        return out
