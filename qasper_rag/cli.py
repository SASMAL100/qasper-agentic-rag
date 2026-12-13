from __future__ import annotations

import argparse
import json
import os
import re
import sys
from datetime import datetime, timezone

from .config import Config


def _slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", s)


def _add_splits(p, default=("train", "dev", "test")):
    p.add_argument("--splits", nargs="+", default=list(default), choices=["train", "dev", "test"],
                   help="splits whose papers are INDEXED (the corpus)")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m qasper_rag", description=__doc__)
    ap.add_argument("--toy", action="store_true", help="offline smoke test: toy data, hashing embedder, mock LLM")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("download", help="download Qasper v0.3")
    p.add_argument("--include-test", action="store_true")

    p = sub.add_parser("build-index", help="chunk + embed the corpus")
    _add_splits(p)
    p.add_argument("--force", action="store_true")
    p.add_argument("--no-embeddings", action="store_true", help="only chunk the corpus (enough for BM25 evaluation)")

    p = sub.add_parser("eval-retrieval", help="retrieval ablation: random / bm25 / dense / hybrid / hybrid_rerank")
    _add_splits(p)
    p.add_argument("--eval-split", default="dev", choices=["train", "dev", "test"])
    p.add_argument("--scope", default="paper", choices=["paper", "corpus"],
                   help="paper = search inside the question's paper (original Qasper setting); corpus = whole index")
    p.add_argument("--methods", nargs="+", default=["random", "bm25", "dense", "hybrid", "hybrid_rerank"])
    p.add_argument("--ks", nargs="+", type=int, default=[1, 3, 5, 10])
    p.add_argument("--no-reranker", action="store_true")

    p = sub.add_parser("eval-e2e", help="end-to-end QA: naive vs hybrid_rerank vs agentic")
    _add_splits(p)
    p.add_argument("--eval-split", default="dev", choices=["train", "dev", "test"])
    p.add_argument("--scope", default="paper", choices=["paper", "corpus"])
    p.add_argument("--pipelines", nargs="+", default=["naive", "hybrid_rerank", "agentic"])
    p.add_argument("--n", type=int, default=500, help="questions to sample (0 = all)")
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--max-rewrites", type=int, default=2)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--judge", action="store_true", help="add LLM-as-judge correctness + faithfulness")
    p.add_argument("--no-faithfulness", action="store_true", help="skip the faithfulness judge (saves 1 LLM call per answer)")
    p.add_argument("--judge-provider"), p.add_argument("--judge-model")
    p.add_argument("--provider"), p.add_argument("--model")

    p = sub.add_parser("report", help="build results/RESULTS.md (+charts), optionally update README")
    p.add_argument("--update-readme", action="store_true")

    p = sub.add_parser("ask", help="ask one question about one paper")
    _add_splits(p)
    p.add_argument("question", nargs="?")
    p.add_argument("--paper-id")
    p.add_argument("--mode", default="agentic", choices=["naive", "hybrid_rerank", "agentic"])
    p.add_argument("--list-papers", type=int, default=0, help="print N paper ids + titles and exit")

    a = ap.parse_args(argv)
    cfg = Config()
    cfg.toy = cfg.toy or a.toy
    os.makedirs(cfg.results_dir, exist_ok=True)

    if a.cmd == "download":
        from .data import download_qasper
        download_qasper(cfg.raw_dir, a.include_test)
        print("done ->", cfg.raw_dir)

    elif a.cmd == "build-index":
        from .indexing import build_index
        build_index(cfg, a.splits, force=a.force, embeddings=not a.no_embeddings)

    elif a.cmd == "eval-retrieval":
        from .data import build_eval, load_papers, resolve_splits
        from .embedders import get_embedder
        from .evaluation import eval_retrieval
        from .indexing import load_index
        from .rerankers import get_reranker
        from .retrieval import Retriever
        methods = [m for m in a.methods if not (a.no_reranker and m == "hybrid_rerank")]
        bm25_only = set(methods) <= {"bm25", "random"}  # no model download / embeddings needed
        chunks, emb, meta = load_index(cfg, a.splits, need_embeddings=not bm25_only)
        reranker = None if (a.no_reranker or bm25_only) else get_reranker(cfg)
        retr = Retriever(chunks, emb, None if bm25_only else get_embedder(cfg), reranker, cfg)
        items, stats = build_eval(load_papers(cfg, [a.eval_split]))
        print("[eval set]", json.dumps(stats))
        if not any(i.has_evidence for i in items):
            sys.exit(f"No answerable questions with evidence in split {a.eval_split!r} (the split may ship without answers).")
        res = eval_retrieval(retr, items, methods, a.ks, a.scope)
        out = {"meta": {"scope": a.scope, "eval_split": "toy" if cfg.toy else a.eval_split, "index_splits": meta["splits"],
                        "n_chunks": meta["n_chunks"], "embed_model": meta["embed_model"],
                        "rerank_model": reranker.name if reranker else "none", "eval_set_stats": stats,
                        "date": datetime.now(timezone.utc).isoformat(timespec="seconds")},
               "methods": res}
        path = os.path.join(cfg.results_dir, f"retrieval_{a.scope}_{out['meta']['eval_split']}.json")
        json.dump(out, open(path, "w"), indent=2)
        print("saved", path)
        for m, r in res.items():
            s = r["summary"]
            print(f"{m:14s} n={r['n']}  hit@1={s['hit@1']['mean']:.3f} hit@5={s['hit@5']['mean']:.3f} "
                  f"mrr={s['mrr']['mean']:.3f}  {r['ms_per_query']:.1f} ms/q")

    elif a.cmd == "eval-e2e":
        from .agent import make_pipelines
        from .data import build_eval, load_papers
        from .embedders import get_embedder
        from .evaluation import eval_e2e
        from .indexing import load_index
        from .llm import get_llm
        from .rerankers import get_reranker
        from .retrieval import Retriever
        chunks, emb, meta = load_index(cfg, a.splits)
        retr = Retriever(chunks, emb, get_embedder(cfg), get_reranker(cfg), cfg)
        llm = get_llm(cfg, a.provider, a.model)
        judge = (get_llm(cfg, a.judge_provider, a.judge_model) if (a.judge_provider or a.judge_model) else llm) if a.judge else None
        pipes = {k: v for k, v in make_pipelines(retr, llm, a.k, a.max_rewrites).items() if k in a.pipelines}
        items, stats = build_eval(load_papers(cfg, [a.eval_split]))
        if not items:
            sys.exit(f"No annotated questions in split {a.eval_split!r}.")
        split = "toy" if cfg.toy else a.eval_split
        out_dir = os.path.join(cfg.results_dir, f"e2e_{split}_{_slug(llm.id)}")
        res, info = eval_e2e(pipes, items, out_dir, n=a.n, seed=a.seed, workers=a.workers, scope=a.scope, judge=judge,
                             faithfulness=not a.no_faithfulness)
        print("[e2e]", json.dumps(info))
        if not res:
            sys.exit("No question was completed by all pipelines yet (rate limit / errors). Progress is saved; re-run later.")
        out = {"meta": {"llm": llm.id, "judge": judge.id if judge else None, "eval_split": split, "scope": a.scope,
                        "k": a.k, "max_rewrites": a.max_rewrites, "seed": a.seed, "index_splits": meta["splits"], **info,
                        "date": datetime.now(timezone.utc).isoformat(timespec="seconds")},
               "pipelines": res}
        path = os.path.join(cfg.results_dir, f"e2e_{split}_{_slug(llm.id)}.json")
        json.dump(out, open(path, "w"), indent=2)
        print("saved", path)
        for n, m in res.items():
            print(f"{n:14s} F1(ans)={m['f1_answerable']['mean']:.3f} F1(all)={m['f1_all']['mean']:.3f} "
                  f"refusalF1={m['refusal']['f1']:.3f} calls={m['avg_llm_calls']:.1f}")
        if info["quota_exhausted"]:
            sys.exit(2)

    elif a.cmd == "report":
        from .report import build_report
        text = build_report(cfg.results_dir, "README.md" if a.update_readme else None)
        print(text)

    elif a.cmd == "ask":
        from .system import load_system
        sysm = load_system(cfg, a.splits)
        if a.list_papers:
            for pid, title in list(sysm.papers.items())[: a.list_papers]:
                print(pid, "|", title)
            return
        if not (a.question and a.paper_id):
            ap.error("ask needs a question and --paper-id (use --list-papers 10 to see ids)")
        res = sysm.pipelines[a.mode].run(a.question, a.paper_id)
        print(f"\nAnswer ({'answerable' if res.answerable else 'refused'}): {res.answer}\n")
        for i in res.citations:
            c = sysm.chunks[i]
            print(f" - [{c.section}] {c.text[:200]}...")
        print("\ntrace:", json.dumps(res.trace, indent=1))


if __name__ == "__main__":
    main()
