from __future__ import annotations

from typing import List

import numpy as np

from .config import Config
from .textutils import tokenize


class Reranker:
    name: str = "base"

    def score(self, query: str, texts: List[str]) -> np.ndarray:
        raise NotImplementedError


class CrossEncoderReranker(Reranker):
    def __init__(self, model_name: str, device: str | None = None, max_length: int = 512):
        from sentence_transformers import CrossEncoder  # lazy: heavy import

        self.name = model_name
        self.model = CrossEncoder(model_name, max_length=max_length, device=device)

    def score(self, query, texts):
        if not texts:
            return np.zeros(0, dtype=np.float32)
        s = self.model.predict([(query, t) for t in texts], batch_size=32, show_progress_bar=False)
        return np.asarray(s, dtype=np.float32).ravel()


class OverlapReranker(Reranker):
    """Jaccard token overlap. Offline stand-in for tests / --toy mode."""

    name = "overlap"

    def score(self, query, texts):
        q = set(tokenize(query))
        out = []
        for t in texts:
            d = set(tokenize(t))
            out.append(len(q & d) / max(len(q | d), 1))
        return np.array(out, dtype=np.float32)


def get_reranker(cfg: Config) -> Reranker:
    return OverlapReranker() if cfg.toy else CrossEncoderReranker(cfg.rerank_model)
