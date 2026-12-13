from __future__ import annotations

import threading
import zlib
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from .bm25 import BM25Index
from .config import Config
from .data import Chunk
from .embedders import Embedder
from .rerankers import Reranker

METHODS = ["random", "bm25", "dense", "hybrid", "hybrid_rerank"]


@dataclass
class Hit:
    idx: int      # global chunk index
    score: float


class Retriever:
    """BM25 + dense retrieval, Reciprocal Rank Fusion and cross-encoder reranking.

    Search can be scoped to one paper (``paper_id``) or run over the whole corpus (``paper_id=None``).
    Chunks of one paper must be contiguous (guaranteed by ``build_chunks``)."""

    def __init__(self, chunks: List[Chunk], embeddings: Optional[np.ndarray], embedder: Optional[Embedder],
                 reranker: Optional[Reranker] = None, cfg: Optional[Config] = None):
        assert embeddings is None or len(chunks) == len(embeddings), "chunks / embeddings mismatch - rebuild the index"
        self.chunks, self.E, self.embedder, self.reranker = chunks, embeddings, embedder, reranker
        self.cfg = cfg or Config()
        self.bm25 = BM25Index([c.ctx for c in chunks])
        self.slices: Dict[str, Tuple[int, int]] = {}
        for i, c in enumerate(chunks):
            s, _ = self.slices.get(c.paper_id, (i, i))
            self.slices[c.paper_id] = (s, i + 1)
        self._rerank_lock = threading.Lock()

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _order(scores: np.ndarray, n: int, positive_only: bool = False) -> np.ndarray:
        n = min(n, len(scores))
        if n <= 0:
            return np.zeros(0, dtype=np.int64)
        idx = np.argpartition(-scores, n - 1)[:n] if n < len(scores) else np.arange(len(scores))
        idx = idx[np.argsort(-scores[idx], kind="stable")]
        return idx[scores[idx] > 0] if positive_only else idx

    def _dense(self, query: str, s: int, e: int) -> np.ndarray:
        q = self.embedder.encode_queries([query])[0]
        return self.E[s:e] @ q

    def paper_range(self, paper_id: Optional[str]) -> Tuple[int, int]:
        if paper_id is None:
            return 0, len(self.chunks)
        if paper_id not in self.slices:
            raise ValueError(f"unknown paper_id {paper_id!r}")
        return self.slices[paper_id]

    # ------------------------------------------------------------------ search
    def search(self, query: str, paper_id: Optional[str] = None, method: str = "hybrid_rerank",
               k: int = 5, pool: Optional[int] = None) -> List[Hit]:
        if method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}")
        pool = pool or self.cfg.pool
        s, e = self.paper_range(paper_id)
        if method == "random":  # floor baseline: seeded per query so runs are reproducible
            order = np.random.default_rng(zlib.crc32(query.encode())).permutation(e - s)[:k]
            return [Hit(s + int(i), 0.0) for i in order]
        if method != "bm25" and self.E is None:
            raise ValueError(f"method {method!r} needs embeddings; the index was built with --no-embeddings")

        if method == "bm25":
            sc = self.bm25.scores(query, s, e)
            return [Hit(s + int(i), float(sc[i])) for i in self._order(sc, k, positive_only=True)]
        if method == "dense":
            sc = self._dense(query, s, e)
            return [Hit(s + int(i), float(sc[i])) for i in self._order(sc, k)]

        # hybrid: RRF over dense + BM25 candidate lists
        dense_sc, bm25_sc = self._dense(query, s, e), self.bm25.scores(query, s, e)
        fused: Dict[int, float] = {}
        for ranking in (self._order(dense_sc, pool), self._order(bm25_sc, pool, positive_only=True)):
            for r, i in enumerate(ranking):
                fused[int(i)] = fused.get(int(i), 0.0) + 1.0 / (self.cfg.rrf_k + r + 1)
        cand = sorted(fused, key=fused.get, reverse=True)[:pool]
        if method == "hybrid" or self.reranker is None:
            return [Hit(s + i, fused[i]) for i in cand[:k]]

        with self._rerank_lock:
            rs = self.reranker.score(query, [self.chunks[s + i].ctx for i in cand])
        order = np.argsort(-rs, kind="stable")[:k]
        return [Hit(s + cand[int(j)], float(rs[int(j)])) for j in order]
