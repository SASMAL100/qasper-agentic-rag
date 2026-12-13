"""FastAPI service.   uvicorn qasper_rag.api:app --port 8000

Env: QRAG_SPLITS="train,dev" (index to load), QRAG_TOY=1 (offline demo), LLM_PROVIDER / LLM_MODEL."""
from __future__ import annotations

import os
import time
from contextlib import asynccontextmanager
from typing import List, Literal, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .config import Config
from .system import System, load_system

_S: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    cfg = Config()
    splits = [s for s in os.environ.get("QRAG_SPLITS", "train,dev,test").split(",") if s]
    _S["sys"] = load_system(cfg, splits)
    yield
    _S.clear()


app = FastAPI(title="Qasper Agentic RAG", version="1.0.0", lifespan=lifespan)


class AskRequest(BaseModel):
    question: str = Field(min_length=3)
    paper_id: Optional[str] = Field(None, description="Restrict retrieval to one paper (recommended)")
    mode: Literal["naive", "hybrid_rerank", "agentic"] = "agentic"


class Citation(BaseModel):
    chunk_id: int
    paper_id: str
    title: str
    section: str
    text: str


class AskResponse(BaseModel):
    answer: str
    answerable: bool
    citations: List[Citation]
    contexts: List[Citation]
    trace: List[dict]
    llm_calls: int
    latency_ms: float


def _system() -> System:
    return _S["sys"]


def _cite(s: System, i: int) -> Citation:
    c = s.chunks[i]
    return Citation(chunk_id=c.idx, paper_id=c.paper_id, title=c.title, section=c.section, text=c.text)


@app.get("/health")
def health():
    s = _system()
    return {"status": "ok", "papers": len(s.papers), "chunks": len(s.chunks), "llm": s.llm.id}


@app.get("/papers")
def papers(q: str = "", limit: int = 20):
    s = _system()
    ql = q.lower()
    out = [{"paper_id": pid, "title": t} for pid, t in s.papers.items() if ql in t.lower()]
    return out[: max(1, min(limit, 200))]


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    s = _system()
    if req.paper_id and req.paper_id not in s.papers:
        raise HTTPException(404, f"unknown paper_id {req.paper_id!r}")
    t = time.perf_counter()
    res = s.pipelines[req.mode].run(req.question, req.paper_id)
    return AskResponse(
        answer=res.answer, answerable=res.answerable, citations=[_cite(s, i) for i in res.citations],
        contexts=[_cite(s, i) for i in res.contexts], trace=res.trace, llm_calls=res.llm_calls,
        latency_ms=(time.perf_counter() - t) * 1000,
    )
