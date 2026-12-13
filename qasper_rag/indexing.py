from __future__ import annotations

import json
import os
import re
import time
from typing import List, Tuple

import numpy as np

from .config import Config
from .data import (Chunk, build_chunks, download_qasper, load_chunks, load_papers, resolve_splits,
                   save_chunks)
from .embedders import get_embedder


def _slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", s)


def index_path(cfg: Config, splits: List[str]) -> str:
    return os.path.join(cfg.index_dir, "-".join(resolve_splits(cfg, splits)))


def build_index(cfg: Config, splits: List[str], force: bool = False, embeddings: bool = True) -> str:
    splits = resolve_splits(cfg, splits)
    if not cfg.toy:
        download_qasper(cfg.raw_dir, include_test="test" in splits)
    out = index_path(cfg, splits)
    os.makedirs(out, exist_ok=True)
    chunks_file = os.path.join(out, "chunks.jsonl")
    emb_file = os.path.join(out, f"emb_{_slug(get_embedder_name(cfg))}.npy")

    papers = load_papers(cfg, splits)
    if force or not os.path.exists(chunks_file):
        chunks = build_chunks(papers, cfg)
        save_chunks(chunks, chunks_file)
    else:
        chunks = load_chunks(chunks_file)
    print(f"[index] {len(papers)} papers -> {len(chunks)} chunks  ({out})")

    if embeddings and (force or not os.path.exists(emb_file)):
        embedder = get_embedder(cfg)
        t = time.time()
        emb = embedder.encode_docs([c.ctx for c in chunks], show_progress=True)
        np.save(emb_file, emb)
        print(f"[index] embedded with {embedder.name} in {time.time() - t:.0f}s -> {emb_file}")
    meta = {"splits": splits, "n_papers": len(papers), "n_chunks": len(chunks), "embed_model": get_embedder_name(cfg) if embeddings else "none (BM25-only index)",
            "max_chunk_words": cfg.max_chunk_words, "chunk_overlap_words": cfg.chunk_overlap_words,
            "section_prefix": cfg.section_prefix}
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    return out


def get_embedder_name(cfg: Config) -> str:
    return "hash-512" if cfg.toy else cfg.embed_model


def load_index(cfg: Config, splits: List[str], need_embeddings: bool = True):
    out = index_path(cfg, splits)
    chunks_file = os.path.join(out, "chunks.jsonl")
    emb_file = os.path.join(out, f"emb_{_slug(get_embedder_name(cfg))}.npy")
    if not (os.path.exists(chunks_file) and (os.path.exists(emb_file) or not need_embeddings)):
        raise FileNotFoundError(f"No index at {out}. Run:  python -m qasper_rag build-index --splits {' '.join(splits)}")
    with open(os.path.join(out, "meta.json")) as f:
        meta = json.load(f)
    emb = np.load(emb_file) if (need_embeddings and os.path.exists(emb_file)) else None
    if emb is None:
        meta = {**meta, "embed_model": "none (BM25-only)"}
    return load_chunks(chunks_file), emb, meta
