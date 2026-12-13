"""Turns results/*.json into results/RESULTS.md + charts, and can splice the tables into README.md."""
from __future__ import annotations

import glob
import json
import os
import re
from typing import List

START, END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"


def _fmt(s: dict | None, pct: bool = True) -> str:
    if not s:
        return "-"
    f = (lambda x: f"{100 * x:.1f}") if pct else (lambda x: f"{x:.3f}")
    return f"{f(s['mean'])} [{f(s['ci'][0])}-{f(s['ci'][1])}]"


def _retrieval_section(path: str) -> str:
    d = json.load(open(path))
    meta = d["meta"]
    lines = [f"### Retrieval - scope: `{meta['scope']}`, eval split: `{meta['eval_split']}`, "
             f"{next(iter(d['methods'].values()))['n']} answerable questions",
             f"Embedder `{meta['embed_model']}`, reranker `{meta['rerank_model']}`, index over splits {meta['index_splits']} "
             f"({meta['n_chunks']} chunks). Values in %, with 95% bootstrap CI.", ""]
    corpus = meta["scope"] == "corpus"
    head = "| Method | Hit@1 | Hit@3 | Hit@5 | Hit@10 | Recall@5 | MRR | nDCG@10 |" + (" PaperHit@5 |" if corpus else "") + " ms/query |"
    lines += [head, "|" + "---|" * (head.count("|") - 1)]
    for m, r in d["methods"].items():
        s = r["summary"]
        row = (f"| {m} | {_fmt(s.get('hit@1'))} | {_fmt(s.get('hit@3'))} | {_fmt(s.get('hit@5'))} | {_fmt(s.get('hit@10'))} | "
               f"{_fmt(s.get('recall@5'))} | {_fmt(s.get('mrr'), False)} | {_fmt(s.get('ndcg@10'), False)} |")
        if corpus:
            row += f" {_fmt(s.get('paper_hit@5'))} |"
        lines.append(row + f" {r['ms_per_query']:.1f} |")
    lines += ["", "Hit@5 by answer type: " + "; ".join(
        f"**{m}**: " + ", ".join(f"{t} {100 * v['hit@5']:.0f}% (n={v['n']})" for t, v in r["by_answer_type"].items())
        for m, r in d["methods"].items()), ""]
    return "\n".join(lines)


def _e2e_section(path: str) -> str:
    d = json.load(open(path))
    meta = d["meta"]
    first = next(iter(d["pipelines"].values()))
    lines = [f"### End-to-end QA - LLM `{meta['llm']}`, eval split `{meta['eval_split']}`, scope `{meta['scope']}`, "
             f"{first['n']} questions ({first['n_answerable']} answerable)",
             "Answer F1 = max token-F1 over annotator references (official Qasper metric). Refusal = detecting "
             "unanswerable questions. Values in %, 95% bootstrap CI where shown. All pipelines are compared on the "
             "same (paired) questions.", ""]
    if meta.get("n_requested") and meta.get("n_paired", 0) < meta["n_requested"]:
        lines.insert(1, f"> **Note:** only {meta['n_paired']} of {meta['n_requested']} sampled questions finished for every "
                        "pipeline (LLM rate limits); the rest are skipped, not counted as wrong.\n")
    judge = "judge_correct" in first
    head = ("| Pipeline | F1 (answerable) | F1 (all) | Context Hit | Refusal P / R / F1 |"
            + (" LLM-judge correct | Faithfulness |" if judge else "") + " LLM calls | ms/q |")
    lines += [head, "|" + "---|" * (head.count("|") - 1)]
    for name, m in d["pipelines"].items():
        r = m["refusal"]
        row = (f"| {name} | {_fmt(m.get('f1_answerable'))} | {_fmt(m['f1_all'])} | {_fmt(m.get('context_hit'))} | "
               f"{100 * r['precision']:.0f} / {100 * r['recall']:.0f} / {100 * r['f1']:.0f} |")
        if judge:
            row += f" {_fmt(m.get('judge_correct'))} | {_fmt(m.get('judge_faithful'))} |"
        lines.append(row + f" {m['avg_llm_calls']:.1f} | {m['avg_latency_ms']:.0f} |")
    lines.append("")
    return "\n".join(lines)


def _charts(results_dir: str, ret_files: List[str], e2e_files: List[str]) -> List[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    out = []
    for p in ret_files:
        d = json.load(open(p))
        ks = [1, 3, 5, 10]
        methods = list(d["methods"])
        fig, ax = plt.subplots(figsize=(7, 4))
        w = 0.8 / max(len(methods), 1)
        for i, m in enumerate(methods):
            vals = [100 * d["methods"][m]["summary"][f"hit@{k}"]["mean"] for k in ks]
            ax.bar(np.arange(len(ks)) + i * w, vals, w, label=m)
        ax.set_xticks(np.arange(len(ks)) + w * (len(methods) - 1) / 2)
        ax.set_xticklabels([f"Hit@{k}" for k in ks])
        ax.set_ylabel("% questions with a gold evidence paragraph retrieved")
        ax.set_title(f"Retrieval ablation ({d['meta']['scope']} scope)")
        ax.legend()
        fig.tight_layout()
        png = p.replace(".json", ".png")
        fig.savefig(png, dpi=140)
        plt.close(fig)
        out.append(png)
    for p in e2e_files:
        d = json.load(open(p))
        names = list(d["pipelines"])
        fig, ax = plt.subplots(figsize=(6, 4))
        f1 = [100 * (d["pipelines"][n].get("f1_answerable") or d["pipelines"][n]["f1_all"])["mean"] for n in names]
        ax.bar(names, f1, color=["#999", "#4a90d9", "#2e7d32"][: len(names)])
        ax.set_ylabel("Answer F1 on answerable questions (%)")
        ax.set_title("End-to-end QA")
        fig.tight_layout()
        png = p.replace(".json", ".png")
        fig.savefig(png, dpi=140)
        plt.close(fig)
        out.append(png)
    return out


def build_report(results_dir: str, readme: str | None = None) -> str:
    ret = sorted(glob.glob(os.path.join(results_dir, "retrieval_*.json")), key=lambda f: ("corpus" in os.path.basename(f), f))
    e2e = sorted(glob.glob(os.path.join(results_dir, "e2e_*.json")))
    if not ret and not e2e:
        raise FileNotFoundError(f"No result files in {results_dir}/ - run eval-retrieval / eval-e2e first.")
    md = ["## Results", ""] + [_retrieval_section(p) for p in ret] + [_e2e_section(p) for p in e2e]
    try:
        for png in _charts(results_dir, ret, e2e):
            md.append(f"![{os.path.basename(png)}]({os.path.relpath(png)})\n")
    except Exception as e:  # charts are optional
        print(f"[warn] charts skipped: {e}")
    text = "\n".join(md)
    with open(os.path.join(results_dir, "RESULTS.md"), "w", encoding="utf-8") as f:
        f.write(text)
    if readme:
        src = open(readme, encoding="utf-8").read()
        body = text.split("\n", 2)[2] if text.startswith("## Results") else text  # README already has the heading
        block = f"{START}\n{body}\n{END}"
        if START in src and END in src:
            src = re.sub(re.escape(START) + r".*?" + re.escape(END), lambda _: block, src, flags=re.S)
        else:
            src += "\n\n" + block + "\n"
        open(readme, "w", encoding="utf-8").write(src)
    return text
