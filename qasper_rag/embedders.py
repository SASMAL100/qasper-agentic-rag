from __future__ import annotations

import zlib
from typing import List

import numpy as np

from .config import Config
from .textutils import tokenize


class Embedder:
    name: str = "base"

    def encode_docs(self, texts: List[str], batch_size: int = 64, show_progress: bool = False) -> np.ndarray:
        raise NotImplementedError

    def encode_queries(self, texts: List[str]) -> np.ndarray:
        raise NotImplementedError


class STEmbedder(Embedder):
    """sentence-transformers wrapper (normalised embeddings => dot product == cosine)."""

    def __init__(self, model_name: str, device: str | None = None, max_seq_length: int = 512):
        from sentence_transformers import SentenceTransformer  # lazy: heavy import

        self.name = model_name
        self.model = SentenceTransformer(model_name, device=device)
        self.model.max_seq_length = max_seq_length
        low = model_name.lower()
        self.q_prefix, self.d_prefix = "", ""
        if "bge" in low and "m3" not in low:
            self.q_prefix = "Represent this sentence for searching relevant passages: "
        elif "e5" in low:
            self.q_prefix, self.d_prefix = "query: ", "passage: "

    def _enc(self, texts, prefix, batch_size, progress):
        return self.model.encode(
            [prefix + t for t in texts], batch_size=batch_size, normalize_embeddings=True,
            show_progress_bar=progress, convert_to_numpy=True,
        ).astype(np.float32)

    def encode_docs(self, texts, batch_size=64, show_progress=False):
        return self._enc(texts, self.d_prefix, batch_size, show_progress)

    def encode_queries(self, texts):
        return self._enc(texts, self.q_prefix, 64, False)


class HashEmbedder(Embedder):
    """Deterministic feature-hashing bag-of-words embedder. Used for offline tests / --toy mode."""

    def __init__(self, dim: int = 512):
        self.name = f"hash-{dim}"
        self.dim = dim

    def _enc(self, texts):
        x = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for tok in tokenize(t):
                x[i, zlib.crc32(tok.encode()) % self.dim] += 1.0
        norms = np.linalg.norm(x, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return x / norms

    def encode_docs(self, texts, batch_size=64, show_progress=False):
        return self._enc(texts)

    def encode_queries(self, texts):
        return self._enc(texts)


def get_embedder(cfg: Config) -> Embedder:
    return HashEmbedder() if cfg.toy else STEmbedder(cfg.embed_model)
