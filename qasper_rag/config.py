from __future__ import annotations

import os
from dataclasses import dataclass, field


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


@dataclass
class Config:
    """Central configuration. Most values can be overridden with QRAG_* env vars."""

    data_dir: str = field(default_factory=lambda: _env("QRAG_DATA_DIR", "data"))
    embed_model: str = field(default_factory=lambda: _env("QRAG_EMBED_MODEL", "BAAI/bge-small-en-v1.5"))
    rerank_model: str = field(default_factory=lambda: _env("QRAG_RERANK_MODEL", "BAAI/bge-reranker-base"))
    # chunking
    max_chunk_words: int = 220
    chunk_overlap_words: int = 40
    section_prefix: bool = True  # prepend the section title to every chunk ("contextual chunking")
    # retrieval
    pool: int = 30  # candidates per retriever before fusion / reranking
    rrf_k: int = 60
    # offline smoke-test mode: hashing embedder + lexical reranker + mock LLM + toy dataset
    toy: bool = field(default_factory=lambda: _env("QRAG_TOY", "0") == "1")

    @property
    def raw_dir(self) -> str:
        return os.path.join(self.data_dir, "raw")

    @property
    def index_dir(self) -> str:
        return os.path.join(self.data_dir, "index_toy" if self.toy else "index")

    @property
    def results_dir(self) -> str:
        return "results_toy" if self.toy else _env("QRAG_RESULTS_DIR", "results")

    @property
    def llm_cache_path(self) -> str:
        return os.path.join(self.data_dir, "llm_cache.sqlite")
