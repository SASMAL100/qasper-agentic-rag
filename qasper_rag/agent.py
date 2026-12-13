r"""Agentic RAG pipeline implemented as a LangGraph state machine.

    retrieve -> grade --(insufficient & budget left)--> rewrite -> retrieve ...
                      \--(sufficient or budget spent)--> generate -> END

``agentic=False`` gives the plain pipeline  retrieve -> generate  (used as ablation baselines).
Evidence found across rewrite attempts is accumulated, so the agent can gather information that no
single query retrieves. The generator may refuse ("answerable": false) when evidence is missing."""
from __future__ import annotations

import operator
import time
from dataclasses import dataclass, field
from typing import Annotated, Dict, List, Optional, TypedDict

from .llm import LLM, parse_json
from .prompts import (GENERATE_SYSTEM, GRADE_SYSTEM, REWRITE_SYSTEM, format_excerpts)
from .retrieval import Retriever


class State(TypedDict, total=False):
    question: str
    paper_id: Optional[str]
    query: str
    attempts: int
    hits: Dict[int, float]
    sufficient: bool
    missing: str
    answerable: bool
    answer: str
    citations: List[int]
    contexts: List[int]
    trace: Annotated[List[dict], operator.add]
    llm_calls: Annotated[int, operator.add]


@dataclass
class RAGResult:
    question: str
    answer: str
    answerable: bool
    citations: List[int]          # chunk indices cited by the generator
    contexts: List[int]           # chunk indices shown to the generator
    trace: List[dict]
    llm_calls: int
    latency_ms: float
    queries: List[str] = field(default_factory=list)


class RAGPipeline:
    def __init__(self, retriever: Retriever, llm: LLM, method: str = "hybrid_rerank", k: int = 5,
                 agentic: bool = False, max_rewrites: int = 2, name: Optional[str] = None):
        self.retriever, self.llm, self.method, self.k = retriever, llm, method, k
        self.agentic, self.max_rewrites = agentic, max_rewrites
        self.name = name or ("agentic" if agentic else method)
        self.graph = self._build_graph()

    # ------------------------------------------------------------------ graph
    def _build_graph(self):
        from langgraph.graph import END, StateGraph

        g = StateGraph(State)
        g.add_node("retrieve", self._retrieve)
        g.add_node("generate", self._generate)
        g.set_entry_point("retrieve")
        if self.agentic:
            g.add_node("grade", self._grade)
            g.add_node("rewrite", self._rewrite)
            g.add_edge("retrieve", "grade")
            g.add_conditional_edges("grade", self._route, {"rewrite": "rewrite", "generate": "generate"})
            g.add_edge("rewrite", "retrieve")
        else:
            g.add_edge("retrieve", "generate")
        g.add_edge("generate", END)
        return g.compile()

    # ------------------------------------------------------------------ helpers
    def _top_contexts(self, hits: Dict[int, float]) -> List[int]:
        return [i for i, _ in sorted(hits.items(), key=lambda kv: kv[1], reverse=True)[: self.k]]

    def _prompt(self, state: State, idxs: List[int]) -> str:
        chunks = [self.retriever.chunks[i] for i in idxs]
        return f"Question: {state['question']}\n\nExcerpts:\n{format_excerpts(chunks)}"

    # ------------------------------------------------------------------ nodes
    def _retrieve(self, state: State) -> dict:
        hits = self.retriever.search(state["query"], paper_id=state.get("paper_id"), method=self.method, k=self.k)
        merged = dict(state.get("hits") or {})
        for h in hits:
            merged[h.idx] = max(h.score, merged.get(h.idx, float("-inf")))
        return {"hits": merged,
                "trace": [{"step": "retrieve", "query": state["query"], "chunks": [h.idx for h in hits]}]}

    def _grade(self, state: State) -> dict:
        idxs = self._top_contexts(state["hits"])
        raw = self.llm.complete("grade", GRADE_SYSTEM, self._prompt(state, idxs), max_tokens=200)
        obj = parse_json(raw) or {}
        suff, missing = bool(obj.get("sufficient", False)), str(obj.get("missing", "") or "")
        return {"sufficient": suff, "missing": missing, "llm_calls": 1,
                "trace": [{"step": "grade", "sufficient": suff, "missing": missing}]}

    def _route(self, state: State) -> str:
        if state.get("sufficient") or state.get("attempts", 0) >= self.max_rewrites:
            return "generate"
        return "rewrite"

    def _rewrite(self, state: State) -> dict:
        user = (f"Question: {state['question']}\nPrevious query: {state['query']}\n"
                f"Missing information: {state.get('missing') or 'unknown'}")
        obj = parse_json(self.llm.complete("rewrite", REWRITE_SYSTEM, user, max_tokens=120)) or {}
        new_q = str(obj.get("query") or "").strip() or f"{state['question']} {state.get('missing', '')}".strip()
        return {"query": new_q, "attempts": state.get("attempts", 0) + 1, "llm_calls": 1,
                "trace": [{"step": "rewrite", "query": new_q}]}

    def _generate(self, state: State) -> dict:
        idxs = self._top_contexts(state["hits"])
        raw = self.llm.complete("generate", GENERATE_SYSTEM, self._prompt(state, idxs), max_tokens=300)
        obj = parse_json(raw)
        if obj is None:  # model ignored the JSON instruction: degrade gracefully
            answer = (raw or "").strip()
            answerable, cites = not answer.lower().startswith("unanswerable") and bool(answer), []
        else:
            answer = str(obj.get("answer") or "").strip()
            answerable = bool(obj.get("answerable", True)) and bool(answer) and not answer.lower().startswith("unanswerable")
            cites = [idxs[int(n) - 1] for n in (obj.get("citations") or [])
                     if str(n).isdigit() and 1 <= int(n) <= len(idxs)]
        if not answerable:
            answer = "Unanswerable"
        return {"answer": answer, "answerable": answerable, "citations": cites, "contexts": idxs, "llm_calls": 1,
                "trace": [{"step": "generate", "answerable": answerable}]}

    # ------------------------------------------------------------------ public API
    def run(self, question: str, paper_id: Optional[str] = None) -> RAGResult:
        t0 = time.perf_counter()
        out = self.graph.invoke({"question": question, "paper_id": paper_id, "query": question, "attempts": 0,
                                 "hits": {}, "trace": [], "llm_calls": 0})
        trace = out.get("trace", [])
        return RAGResult(
            question=question, answer=out["answer"], answerable=out["answerable"], citations=out.get("citations", []),
            contexts=out.get("contexts", []), trace=trace, llm_calls=out.get("llm_calls", 0),
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            queries=[t["query"] for t in trace if t["step"] in ("retrieve",)],
        )


def make_pipelines(retriever: Retriever, llm: LLM, k: int = 5, max_rewrites: int = 2) -> Dict[str, RAGPipeline]:
    return {
        "naive": RAGPipeline(retriever, llm, method="dense", k=k, agentic=False, name="naive"),
        "hybrid_rerank": RAGPipeline(retriever, llm, method="hybrid_rerank", k=k, agentic=False, name="hybrid_rerank"),
        "agentic": RAGPipeline(retriever, llm, method="hybrid_rerank", k=k, agentic=True,
                               max_rewrites=max_rewrites, name="agentic"),
    }
