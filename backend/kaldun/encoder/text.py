"""Text encoders behind one interface.

Production default: frozen sentence-transformers (bge-small/large — config).
Sandbox default: deterministic feature-hashing n-gram encoder — no weights to
download, stable across runs, adequate for clustering topical news and for
templated question embeddings. Same dimensionality, same call sites; swapping
is one config line (KALDUN_TEXT_BACKEND=sentence-transformers).
"""

from __future__ import annotations

import hashlib
import math
import re
from typing import Protocol

import numpy as np

from kaldun.config import Settings

_TOKEN_RE = re.compile(r"[a-z0-9$%\.]+")
_STOP = {
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "as", "at", "for", "by",
    "is", "are", "was", "be", "with", "after", "amid", "its", "their", "from", "this",
    "that", "it", "into", "over", "under", "near", "up", "down", "out", "off",
}


class TextEncoder(Protocol):
    name: str
    dim: int

    def encode(self, texts: list[str]) -> np.ndarray: ...


class HashingTextEncoder:
    """Signed feature hashing over stopword-filtered words and word bigrams; L2-normalized.

    Content words carry the topical signature — char n-grams were tested and blur
    topic boundaries for short headline-length text, so they are deliberately omitted.
    """

    def __init__(self, dim: int = 384):
        self.name = f"hashing-{dim}"
        self.dim = dim

    @staticmethod
    def _tokens(text: str) -> list[str]:
        raw = _TOKEN_RE.findall(text.lower())
        words = [w for w in raw if w not in _STOP]
        feats = list(words)
        feats += [f"{a}_{b}" for a, b in zip(words, words[1:], strict=False)]
        return feats

    def encode(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for r, text in enumerate(texts):
            for tok in self._tokens(text):
                h = int.from_bytes(hashlib.md5(tok.encode()).digest()[:8], "little")
                idx = h % self.dim
                sign = 1.0 if (h >> 60) & 1 else -1.0
                out[r, idx] += sign
            norm = math.sqrt(float((out[r] ** 2).sum()))
            if norm > 0:
                out[r] /= norm
        return out


class SentenceTransformerEncoder:
    """Frozen pretrained embedding model (spec §1.1). Requires the [live] extra + model weights."""

    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer  # lazy: optional dependency

        self._model = SentenceTransformer(model_name)
        self.name = model_name
        self.dim = int(self._model.get_sentence_embedding_dimension())

    def encode(self, texts: list[str]) -> np.ndarray:
        return np.asarray(
            self._model.encode(texts, normalize_embeddings=True, show_progress_bar=False),
            dtype=np.float32,
        )


def get_text_encoder(settings: Settings) -> TextEncoder:
    if settings.text_backend == "sentence-transformers":
        return SentenceTransformerEncoder(settings.st_model_name)
    return HashingTextEncoder(settings.embed_dim)
