from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

from .agent import RAGPipeline, make_pipelines
from .config import Config
from .data import Chunk
from .embedders import get_embedder
from .indexing import load_index
from .llm import LLM, get_llm
from .rerankers import get_reranker
from .retrieval import Retriever


@dataclass
class System:
    cfg: Config
    chunks: List[Chunk]
    retriever: Retriever
    llm: LLM
    pipelines: Dict[str, RAGPipeline]
    papers: Dict[str, str]  # paper_id -> title


def load_system(cfg: Optional[Config] = None, splits: Optional[List[str]] = None, k: int = 5,
                with_reranker: bool = True, llm: Optional[LLM] = None) -> System:
    cfg = cfg or Config()
    splits = splits or ["train", "dev", "test"]
    chunks, emb, _ = load_index(cfg, splits)
    retriever = Retriever(chunks, emb, get_embedder(cfg), get_reranker(cfg) if with_reranker else None, cfg)
    llm = llm or get_llm(cfg)
    papers = {}
    for c in chunks:
        papers.setdefault(c.paper_id, c.title)
    return System(cfg, chunks, retriever, llm, make_pipelines(retriever, llm, k=k), papers)
