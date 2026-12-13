from __future__ import annotations

from collections import Counter
from typing import Dict, List, Optional

import numpy as np
from scipy import sparse

from .textutils import tokenize


class BM25Index:
    """Sparse-matrix BM25 (Okapi). Scores any contiguous row range, so a per-paper search is cheap
    and a corpus-wide search over ~100k chunks takes milliseconds (no Python loop over documents)."""

    def __init__(self, docs: List[str], k1: float = 1.5, b: float = 0.75):
        self.n = len(docs)
        vocab: Dict[str, int] = {}
        rows, cols, vals = [], [], []
        doc_len = np.zeros(self.n, dtype=np.float32)
        for i, d in enumerate(docs):
            toks = tokenize(d)
            doc_len[i] = len(toks)
            for t, c in Counter(toks).items():
                j = vocab.setdefault(t, len(vocab))
                rows.append(i)
                cols.append(j)
                vals.append(c)
        self.vocab = vocab
        v = max(len(vocab), 1)
        rows_a, cols_a, tf = np.array(rows, dtype=np.int64), np.array(cols, dtype=np.int64), np.array(vals, dtype=np.float32)
        df = np.bincount(cols_a, minlength=v).astype(np.float32)
        idf = np.log(1.0 + (self.n - df + 0.5) / (df + 0.5)).astype(np.float32)
        avgdl = float(doc_len.mean()) if self.n else 1.0
        denom = tf + k1 * (1.0 - b + b * doc_len[rows_a] / max(avgdl, 1e-9))
        w = idf[cols_a] * tf * (k1 + 1.0) / denom
        self.csr = sparse.csr_matrix((w, (rows_a, cols_a)), shape=(self.n, v), dtype=np.float32)
        self.csc = self.csr.tocsc()

    def scores(self, query: str, start: int = 0, end: Optional[int] = None) -> np.ndarray:
        end = self.n if end is None else end
        idx = sorted({self.vocab[t] for t in tokenize(query) if t in self.vocab})
        if not idx:
            return np.zeros(end - start, dtype=np.float32)
        if start == 0 and end == self.n:
            return np.asarray(self.csc[:, idx].sum(axis=1)).ravel()
        sub = self.csr[start:end]
        return np.asarray(sub[:, idx].sum(axis=1)).ravel()
