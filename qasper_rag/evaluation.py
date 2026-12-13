"""Retrieval ablations and end-to-end (answer + refusal) evaluation."""
from __future__ import annotations

import json
import os
import random
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Optional, Sequence

import numpy as np
from tqdm import tqdm

from .agent import RAGPipeline
from .data import EvalItem
from .llm import LLM, QuotaExhausted, parse_json
from .metrics import qa_f1, refusal_metrics, retrieval_metrics, summarize
from .prompts import JUDGE_CORRECT_SYSTEM, JUDGE_FAITHFUL_SYSTEM, format_excerpts
from .retrieval import Retriever


# ----------------------------------------------------------------------------- retrieval
def eval_retrieval(retriever: Retriever, items: List[EvalItem], methods: Sequence[str], ks=(1, 3, 5, 10),
                   scope: str = "paper", progress: bool = True) -> Dict[str, dict]:
    ks = sorted(set(ks) | {10})
    items = [it for it in items if it.has_evidence and (scope == "corpus" or it.paper_id in retriever.slices)]
    out: Dict[str, dict] = {}
    for method in methods:
        rows, by_type, elapsed = [], defaultdict(list), 0.0
        for it in tqdm(items, desc=f"{method} [{scope}]", disable=not progress):
            t = time.perf_counter()
            hits = retriever.search(it.question, paper_id=it.paper_id if scope == "paper" else None,
                                    method=method, k=max(ks))
            elapsed += time.perf_counter() - t
            paras = [retriever.chunks[h.idx].para_key for h in hits]
            m = retrieval_metrics(paras, it.gold_paras, ks)
            if scope == "corpus":
                pids = [retriever.chunks[h.idx].paper_id for h in hits]
                for k in ks:
                    m[f"paper_hit@{k}"] = float(it.paper_id in pids[:k])
            rows.append(m)
            by_type[it.answer_type].append(m)
        out[method] = {
            "n": len(rows),
            "summary": summarize(rows),
            "by_answer_type": {t: {k: v["mean"] for k, v in summarize(r, ["hit@5", "mrr"], n_boot=200).items()} | {"n": len(r)}
                               for t, r in by_type.items()},
            "ms_per_query": 1000.0 * elapsed / max(len(rows), 1),
        }
    return out


# ----------------------------------------------------------------------------- end-to-end
def _judge_correct(judge: LLM, item: EvalItem, pred: str) -> float:
    user = (f"Question: {item.question}\nReference answers (any one is acceptable):\n"
            + "\n".join(f"- {r}" for r in sorted(set(item.references))) + f"\n\nPredicted answer: {pred}")
    v = (parse_json(judge.complete("judge_correct", JUDGE_CORRECT_SYSTEM, user, max_tokens=60)) or {}).get("verdict", "")
    return {"correct": 1.0, "partial": 0.5}.get(str(v).lower(), 0.0)


def _judge_faithful(judge: LLM, retriever: Retriever, ctx_idx: List[int], pred: str) -> float:
    user = f"Excerpts:\n{format_excerpts([retriever.chunks[i] for i in ctx_idx])}\n\nAnswer: {pred}"
    v = (parse_json(judge.complete("judge_faithful", JUDGE_FAITHFUL_SYSTEM, user, max_tokens=60)) or {}).get("supported")
    return 1.0 if v is True else 0.0


def _run_one(pipe: RAGPipeline, item: EvalItem, scope: str, judge: Optional[LLM], faithfulness: bool = True) -> dict:
    res = pipe.run(item.question, item.paper_id if scope == "paper" else None)
    pred = res.answer if res.answerable else "Unanswerable"
    paras = {pipe.retriever.chunks[i].para_key for i in res.contexts}
    row = {
        "qid": item.qid, "paper_id": item.paper_id, "question": item.question, "answer_type": item.answer_type,
        "gold_unanswerable": item.unanswerable, "references": item.references, "prediction": pred,
        "pred_unanswerable": not res.answerable, "f1": qa_f1(pred, item.references),
        "context_hit": (float(bool(paras & set(item.gold_paras))) if item.has_evidence else None),
        "llm_calls": res.llm_calls, "latency_ms": res.latency_ms,
        "queries": [t["query"] for t in res.trace if t["step"] in ("retrieve", "rewrite")][:6],
        "contexts": res.contexts, "citations": res.citations,
    }
    if judge is not None:
        row["judge_correct"] = _judge_correct(judge, item, pred)
        row["judge_faithful"] = (_judge_faithful(judge, pipe.retriever, res.contexts, pred)
                                 if (faithfulness and res.answerable) else None)
    return row


def compute_e2e_metrics(rows: List[dict]) -> dict:
    if not rows:
        return {"n": 0, "n_answerable": 0}
    answerable = [r for r in rows if not r["gold_unanswerable"]]
    m = {
        "n": len(rows), "n_answerable": len(answerable),
        "f1_all": summarize(rows, ["f1"])["f1"],
        "f1_answerable": summarize(answerable, ["f1"]).get("f1"),
        "refusal": refusal_metrics([r["gold_unanswerable"] for r in rows], [r["pred_unanswerable"] for r in rows]),
        "context_hit": summarize([r for r in rows if r.get("context_hit") is not None], ["context_hit"]).get("context_hit"),
        "avg_llm_calls": float(np.mean([r["llm_calls"] for r in rows])) if rows else 0.0,
        "avg_latency_ms": float(np.mean([r["latency_ms"] for r in rows])) if rows else 0.0,
        "f1_by_type": {t: float(np.mean([r["f1"] for r in rows if r["answer_type"] == t]))
                       for t in sorted({r["answer_type"] for r in rows})},
    }
    if all("judge_correct" in r for r in rows):
        m["judge_correct"] = summarize(rows, ["judge_correct"])["judge_correct"]
        faith = [r for r in rows if r.get("judge_faithful") is not None]
        m["judge_faithful"] = summarize(faith, ["judge_faithful"]).get("judge_faithful")
    return m


def eval_e2e(pipelines: Dict[str, RAGPipeline], items: List[EvalItem], out_dir: str, n: int = 0, seed: int = 0,
             workers: int = 8, scope: str = "paper", judge: Optional[LLM] = None, faithfulness: bool = True):
    """Runs every pipeline on the SAME random sample, question by question, so pairs complete together.

    * resumable: finished (pipeline, question) rows live in <out_dir>/<pipeline>.jsonl and are never redone
    * a failed LLM call skips only that (pipeline, question); it is retried on the next run
    * if the provider's quota is exhausted the run stops cleanly (progress is saved)
    * metrics are computed on the questions completed by ALL pipelines (paired comparison)
    Returns (metrics_per_pipeline, info)."""
    items = sorted((it for it in items if scope == "corpus" or
                    all(it.paper_id in p.retriever.slices for p in pipelines.values())), key=lambda it: it.qid)
    if n and n < len(items):
        items = random.Random(seed).sample(items, n)
    os.makedirs(out_dir, exist_ok=True)

    done: Dict[str, Dict[str, dict]] = {}
    for name in pipelines:
        path = os.path.join(out_dir, f"{name}.jsonl")
        done[name] = {}
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                done[name] = {r["qid"]: r for r in map(json.loads, f)}
    locks = {name: threading.Lock() for name in pipelines}
    stop, quota_msg, failures = threading.Event(), [""], [0]

    def work(it: EvalItem):
        for name, pipe in pipelines.items():
            if it.qid in done[name]:
                continue
            if stop.is_set():
                return
            try:
                row = _run_one(pipe, it, scope, judge, faithfulness)
            except QuotaExhausted as e:
                quota_msg[0] = str(e)
                stop.set()
                return
            except Exception as e:  # keep going; this (pipeline, question) is retried on the next run
                failures[0] += 1
                print(f"[warn] {name} {it.qid}: {type(e).__name__}: {str(e)[:150]}")
                continue
            with locks[name]:
                with open(os.path.join(out_dir, f"{name}.jsonl"), "a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                done[name][it.qid] = row

    todo = [it for it in items if any(it.qid not in done[name] for name in pipelines)]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(work, it) for it in todo]
        for fut in tqdm(as_completed(futs), total=len(futs), desc="e2e (all pipelines)"):
            fut.result()

    common = [it.qid for it in items if all(it.qid in done[name] for name in pipelines)]
    results = {name: compute_e2e_metrics([done[name][q] for q in common]) for name in pipelines} if common else {}
    info = {"n_requested": len(items), "n_paired": len(common), "n_failed_calls": failures[0],
            "completed_per_pipeline": {name: sum(it.qid in done[name] for it in items) for name in pipelines},
            "quota_exhausted": stop.is_set(), "quota_message": quota_msg[0]}
    if stop.is_set():
        print("\n!! LLM quota exhausted - progress is saved. Wait for the quota to reset (or switch model/key) and "
              "re-run the same command: finished questions are skipped and cached calls cost nothing.")
    return results, info
