# Agentic RAG over scientific papers (Qasper)

A production-style **Retrieval-Augmented Generation** system that answers questions about NLP research papers, cites its sources, **refuses when the paper does not contain the answer**, and is **evaluated on the full Qasper benchmark** (1,585 papers, 5,049 questions) with reproducible numbers and confidence intervals.

It is built to answer the questions a GenAI interviewer actually asks: *which dataset, how did you measure it, what did each component add, and what fails?*

## What it does

```mermaid
flowchart LR
    Q[Question + paper] --> R["Retrieve<br/>dense (bge) + BM25 -> RRF fusion"]
    R --> RR[Cross-encoder rerank]
    RR --> G{"Grader LLM<br/>enough evidence?"}
    G -- no, budget left --> W[Rewrite query] --> R
    G -- yes / budget spent --> A["Generator LLM<br/>answer + citations<br/>or 'Unanswerable'"]
```

* **Hybrid retrieval** - dense embeddings + BM25 (own sparse-matrix implementation, millisecond-fast) fused with Reciprocal Rank Fusion, then a cross-encoder reranker.
* **Agentic loop (LangGraph)** - an LLM grades whether the retrieved excerpts suffice; if not it rewrites the query and retrieves again, accumulating evidence across attempts (max 2 rewrites).
* **Grounded answers** - JSON output with citations to the excerpts used; the model may answer `Unanswerable`.
* **Evaluation harness** - retrieval ablation (BM25 / dense / hybrid / hybrid+rerank), end-to-end ablation (naive / hybrid+rerank / agentic), refusal precision/recall, LLM-as-judge correctness and faithfulness, bootstrap 95% CIs, per-answer-type breakdown, resumable runs with an on-disk LLM cache.
* **Serving** - FastAPI service, Streamlit demo (shows the agent trace), Dockerfile, CI.

## Dataset: Qasper

[Qasper](https://allenai.org/data/qasper) (Dasigi et al., NAACL 2021, CC BY 4.0) contains information-seeking questions written by readers of NLP papers and answered by experts, **with the evidence paragraphs annotated**. That makes retrieval measurable directly (did we retrieve the gold paragraph?), not just through the final answer. Answer types: extractive, abstractive, yes/no and unanswerable.

| | |
|---|---|
| Corpus indexed (default) | all 1,585 papers (`train` + `dev` + `test`) = **81,071 chunks** - every paragraph of every paper, abstract included |
| Evaluation questions | `dev` (1,005 questions) for development, `test` (1,451) for the final number. Of these, 886 / 1,297 are answerable with *text* evidence and are used for retrieval metrics |
| Evidence mapping | ~95% of gold evidence strings map to a paragraph; the rest are section headings or 1-2 word fragments, and figure/table evidence (`FLOAT SELECTED`) is skipped |
| Chunking | paragraph = chunk (paragraphs over 220 words are split with 40-word overlap); the section title is prepended ("contextual chunking") |

### Evaluation scopes (important design decision)

Many Qasper questions are anchored in one paper ("What baselines do they use?") and make no sense without knowing which paper. So:

* **`--scope paper` (primary, matches the original Qasper task)** - retrieval is restricted to the paper the question was asked about, while the index still holds the whole corpus (this is how a real system with a document picker works).
* **`--scope corpus` (diagnostic)** - search the entire corpus. We additionally report *PaperHit@k* (did the right paper show up?). Numbers are much lower (see Results): this quantifies how paper-specific the questions are.

## Quickstart

```bash
pip install -r requirements.txt -r requirements-ui.txt

# 1) 30-second offline smoke test: toy data, hashing embedder, mock LLM (no downloads, no keys)
make toy && make test
```

The toy run only checks that the plumbing works; its numbers are meaningless.

### Full run on real Qasper

**Unattended / overnight:** `cp .env.example .env` (add your key), then `tmux new -s rag` and `bash run_all.sh`. It runs every step below in order, logs to `logs/`, and keeps going if one step fails.

```bash
export ANTHROPIC_API_KEY=...        # or: export LLM_PROVIDER=openai OPENAI_API_KEY=...
                                     # or: export LLM_PROVIDER=ollama LLM_MODEL=llama3.1:8b   (free, local)
python -m qasper_rag download --include-test               # Qasper v0.3 -> data/raw/  (or copy qasper-{train,dev,test}-v0.3.json there)
python -m qasper_rag build-index                           # chunk + embed all 81k chunks (use a GPU / Colab)

# develop on dev, then report test once
python -m qasper_rag eval-retrieval --eval-split dev  --scope paper
python -m qasper_rag eval-retrieval --eval-split dev  --scope corpus
python -m qasper_rag eval-e2e       --eval-split dev  --n 100 --judge      # check cost first
python -m qasper_rag eval-e2e       --eval-split test --n 0   --judge      # final run (n 0 = all)
python -m qasper_rag eval-retrieval --eval-split test --scope paper

python -m qasper_rag report --update-readme                # fills the Results section below
```

* `--n 0` evaluates every question of the split; start with `--n 100` to see cost and latency first. The agentic pipeline makes up to ~6 LLM calls per question.
* **No GPU / no model download yet?** `python -m qasper_rag build-index --no-embeddings` followed by `eval-retrieval --methods random bm25` runs the lexical baselines in seconds (this is how the BM25 rows below were produced).
* Runs are **resumable** and LLM calls are **cached** in `data/llm_cache.sqlite`; re-running after a crash or a config tweak only pays for what changed.
* Use a *different* model as judge to avoid self-preference: `--judge-provider openai --judge-model ...`.
* Bigger embedder/reranker: `QRAG_EMBED_MODEL=BAAI/bge-base-en-v1.5 QRAG_RERANK_MODEL=BAAI/bge-reranker-large`.
* Index a subset for quick experiments: `--splits dev` (281 papers).

#### Google Colab (free GPU)

```python
!git clone https://github.com/<you>/qasper-agentic-rag && cd qasper-agentic-rag && pip install -r requirements.txt
import os; os.environ["ANTHROPIC_API_KEY"] = "..."
!cd qasper-agentic-rag && python -m qasper_rag download --include-test && python -m qasper_rag build-index
```

### Try it interactively

```bash
python -m qasper_rag ask --list-papers 5
python -m qasper_rag ask --paper-id <id> "What datasets do they use?"
make app        # Streamlit UI with citations and the agent trace
make api        # FastAPI: POST /ask  {"question": "...", "paper_id": "...", "mode": "agentic"}
docker compose up --build   # api on :8000, UI on :8501 (mounts ./data)
```

## Results

> **Status:** retrieval results are measured on the full Qasper corpus (dev and test splits). End-to-end results (naive vs hybrid+rerank vs agentic) are measured on 100 dev questions (generator `gemini-3.5-flash-lite`, judge `gemini-3.1-flash-lite`, no faithfulness judge); the test-split end-to-end run is pending.

<!-- RESULTS:START -->
### Retrieval - scope: `paper`, eval split: `dev`, 886 answerable questions
Embedder `BAAI/bge-small-en-v1.5`, reranker `BAAI/bge-reranker-base`, index over splits ['train', 'dev', 'test'] (81071 chunks). Values in %, with 95% bootstrap CI.

| Method | Hit@1 | Hit@3 | Hit@5 | Hit@10 | Recall@5 | MRR | nDCG@10 | ms/query |
|---|---|---|---|---|---|---|---|---|
| random | 5.2 [3.8-6.7] | 14.8 [12.4-17.0] | 24.4 [21.4-27.1] | 39.6 [36.5-42.7] | 14.5 [12.4-16.5] | 0.134 [0.118-0.149] | 0.146 [0.131-0.159] | 0.0 |
| bm25 | 23.9 [21.0-26.8] | 46.7 [43.2-50.1] | 59.4 [56.1-62.6] | 73.8 [71.0-76.6] | 45.3 [42.4-48.3] | 0.385 [0.360-0.409] | 0.409 [0.387-0.430] | 0.2 |
| dense | 30.5 [27.4-33.6] | 58.2 [55.0-61.4] | 69.4 [66.3-72.5] | 83.5 [80.9-85.9] | 54.3 [51.3-57.2] | 0.469 [0.445-0.495] | 0.491 [0.468-0.514] | 30.2 |
| hybrid | 31.2 [28.1-34.2] | 56.4 [53.2-59.5] | 70.4 [67.5-73.3] | 84.3 [81.7-86.7] | 55.1 [52.2-57.9] | 0.473 [0.448-0.498] | 0.499 [0.477-0.522] | 20.9 |
| hybrid_rerank | 26.1 [23.1-28.9] | 53.0 [49.8-56.2] | 66.7 [63.5-69.6] | 83.3 [80.8-85.8] | 52.1 [49.1-54.9] | 0.430 [0.405-0.453] | 0.474 [0.453-0.496] | 249.4 |

Hit@5 by answer type: **random**: extractive 24% (n=540), abstractive 24% (n=246), boolean 28% (n=100); **bm25**: extractive 61% (n=540), abstractive 60% (n=246), boolean 49% (n=100); **dense**: extractive 73% (n=540), abstractive 68% (n=246), boolean 55% (n=100); **hybrid**: extractive 74% (n=540), abstractive 70% (n=246), boolean 53% (n=100); **hybrid_rerank**: extractive 70% (n=540), abstractive 67% (n=246), boolean 49% (n=100)

### Retrieval - scope: `paper`, eval split: `test`, 1297 answerable questions
Embedder `BAAI/bge-small-en-v1.5`, reranker `BAAI/bge-reranker-base`, index over splits ['train', 'dev', 'test'] (81071 chunks). Values in %, with 95% bootstrap CI.

| Method | Hit@1 | Hit@3 | Hit@5 | Hit@10 | Recall@5 | MRR | nDCG@10 | ms/query |
|---|---|---|---|---|---|---|---|---|
| random | 5.9 [4.6-7.0] | 15.2 [13.2-17.2] | 24.1 [22.0-26.5] | 43.5 [40.9-46.3] | 12.5 [11.1-13.9] | 0.143 [0.130-0.157] | 0.146 [0.135-0.157] | 0.0 |
| bm25 | 26.3 [23.8-28.8] | 49.7 [47.0-52.3] | 62.6 [59.9-65.2] | 75.6 [73.3-77.7] | 43.7 [41.3-45.8] | 0.411 [0.389-0.431] | 0.412 [0.394-0.430] | 0.2 |
| dense | 38.2 [35.7-40.9] | 62.5 [60.0-65.4] | 73.5 [71.0-75.8] | 84.9 [83.0-86.8] | 55.0 [52.7-57.3] | 0.529 [0.508-0.551] | 0.518 [0.500-0.536] | 14.3 |
| hybrid | 35.7 [33.1-38.2] | 61.1 [58.5-63.7] | 73.3 [71.0-75.6] | 86.5 [84.6-88.4] | 54.7 [52.5-56.9] | 0.514 [0.493-0.535] | 0.516 [0.498-0.532] | 10.1 |
| hybrid_rerank | 30.5 [28.1-33.0] | 60.8 [58.1-63.4] | 72.4 [70.1-74.8] | 87.4 [85.7-89.2] | 52.6 [50.2-54.9] | 0.484 [0.464-0.504] | 0.499 [0.482-0.516] | 204.9 |

Hit@5 by answer type: **random**: abstractive 22% (n=332), extractive 25% (n=768), boolean 25% (n=197); **bm25**: abstractive 61% (n=332), extractive 63% (n=768), boolean 63% (n=197); **dense**: abstractive 74% (n=332), extractive 76% (n=768), boolean 61% (n=197); **hybrid**: abstractive 72% (n=332), extractive 76% (n=768), boolean 66% (n=197); **hybrid_rerank**: abstractive 72% (n=332), extractive 74% (n=768), boolean 65% (n=197)

### Retrieval - scope: `corpus`, eval split: `dev`, 886 answerable questions
Embedder `BAAI/bge-small-en-v1.5`, reranker `BAAI/bge-reranker-base`, index over splits ['train', 'dev', 'test'] (81071 chunks). Values in %, with 95% bootstrap CI.

| Method | Hit@1 | Hit@3 | Hit@5 | Hit@10 | Recall@5 | MRR | nDCG@10 | PaperHit@5 | ms/query |
|---|---|---|---|---|---|---|---|---|---|
| random | 0.0 [0.0-0.0] | 0.0 [0.0-0.0] | 0.0 [0.0-0.0] | 0.0 [0.0-0.0] | 0.0 [0.0-0.0] | 0.000 [0.000-0.000] | 0.000 [0.000-0.000] | 0.6 [0.1-1.0] | 1.1 |
| bm25 | 5.0 [3.5-6.4] | 11.5 [9.5-13.7] | 14.9 [12.6-17.2] | 18.6 [16.0-21.2] | 10.2 [8.6-12.1] | 0.091 [0.075-0.106] | 0.091 [0.076-0.106] | 36.6 [33.5-39.7] | 0.4 |
| dense | 5.4 [4.1-7.0] | 10.3 [8.4-12.2] | 13.2 [11.1-15.3] | 17.4 [14.9-19.9] | 9.0 [7.3-10.7] | 0.087 [0.072-0.103] | 0.085 [0.070-0.099] | 28.2 [25.4-31.2] | 29.2 |
| hybrid | 7.1 [5.5-9.0] | 12.3 [10.2-14.6] | 16.5 [14.0-18.7] | 21.6 [18.7-24.2] | 11.8 [9.8-13.8] | 0.111 [0.093-0.129] | 0.110 [0.093-0.126] | 33.5 [30.5-36.7] | 37.6 |
| hybrid_rerank | 7.0 [5.3-8.7] | 14.3 [12.2-16.7] | 17.6 [15.1-20.0] | 22.2 [19.5-24.8] | 12.4 [10.4-14.3] | 0.115 [0.098-0.132] | 0.115 [0.098-0.131] | 36.0 [33.0-39.2] | 173.2 |

Hit@5 by answer type: **random**: extractive 0% (n=540), abstractive 0% (n=246), boolean 0% (n=100); **bm25**: extractive 12% (n=540), abstractive 22% (n=246), boolean 11% (n=100); **dense**: extractive 13% (n=540), abstractive 16% (n=246), boolean 10% (n=100); **hybrid**: extractive 15% (n=540), abstractive 22% (n=246), boolean 13% (n=100); **hybrid_rerank**: extractive 17% (n=540), abstractive 22% (n=246), boolean 12% (n=100)

### End-to-end QA - LLM `openai:gemini-3.5-flash-lite`, eval split `dev`, scope `paper`, 100 questions (92 answerable)
Answer F1 = max token-F1 over annotator references (official Qasper metric). Refusal = detecting unanswerable questions. Values in %, 95% bootstrap CI where shown. All pipelines are compared on the same (paired) questions.

| Pipeline | F1 (answerable) | F1 (all) | Context Hit | Refusal P / R / F1 | LLM-judge correct | Faithfulness | LLM calls | ms/q |
|---|---|---|---|---|---|---|---|---|
| naive | 42.8 [34.7-50.4] | 46.3 [38.8-53.7] | 68.2 [58.0-77.3] | 19 / 88 / 32 | 58.0 [49.5-67.5] | - | 1.0 | 506 |
| hybrid_rerank | 42.0 [33.7-49.7] | 45.6 [37.9-53.8] | 69.3 [60.2-78.4] | 19 / 88 / 32 | 59.0 [50.0-68.5] | - | 1.0 | 801 |
| agentic | 46.9 [38.8-54.9] | 50.1 [42.2-57.7] | 80.7 [72.7-88.6] | 25 / 88 / 39 | 65.0 [56.0-74.0] | - | 3.7 | 21778 |

![retrieval_paper_dev.png](results/retrieval_paper_dev.png)

![retrieval_paper_test.png](results/retrieval_paper_test.png)

![retrieval_corpus_dev.png](results/retrieval_corpus_dev.png)

![e2e_dev_openai_gemini-3.5-flash-lite.png](results/e2e_dev_openai_gemini-3.5-flash-lite.png)

<!-- RESULTS:END -->

### Paired significance tests (dev, 100 questions)

Per-question differences between pipelines on the same questions, 10,000 bootstrap resamples. Context hit uses the 88 questions with text evidence, answer F1 the 92 answerable questions.

| Comparison | Metric | Difference (pts) | 95% CI |
|---|---|---|---|
| agentic vs hybrid+rerank | Context hit | +11.4 | [+3.4, +19.3] |
| agentic vs naive | Context hit | +12.5 | [+2.3, +22.7] |
| agentic vs hybrid+rerank | LLM-judge correct | +6.0 | [+0.5, +12.0] |
| agentic vs naive | LLM-judge correct | +7.0 | [-1.0, +15.5] |
| agentic vs hybrid+rerank | Answer F1 | +4.9 | [+0.4, +10.0] |
| agentic vs naive | Answer F1 | +4.1 | [-2.9, +10.9] |
| hybrid+rerank vs naive | Answer F1 | -0.8 | [-7.5, +6.0] |

Only the context-hit gains are clearly separated from zero; the answer-level gains are small and borderline at n=100. Latency (ms/q) in the table above includes client-side rate limiting for the free-tier API (`LLM_RPM=10`), so LLM calls per question is the fair cost measure. The faithfulness judge was not run, and the model over-refuses (refusal precision 19-25%), which is the main remaining error.

## Metrics

| Metric | Meaning |
|---|---|
| Hit@k / Recall@k | a gold evidence paragraph (all gold paragraphs for Recall) is among the top-k chunks |
| MRR, nDCG@10 | rank-aware retrieval quality |
| Answer F1 | max token-F1 against the annotators' answers (official Qasper metric); `Unanswerable` is a valid answer |
| Refusal P/R/F1 | detecting questions that annotators marked unanswerable (majority vote) |
| LLM-judge correctness | strict LLM grader vs. reference answers (token-F1 penalises correct paraphrases) |
| Faithfulness | every claim of the answer supported by the retrieved excerpts |
| Context Hit | the final context handed to the generator contains a gold paragraph |

## Project layout

```
qasper_rag/
  data.py         download, parsing, paragraph chunking, evidence -> paragraph mapping, eval set
  bm25.py         sparse-matrix BM25 (scores any row range => per-paper or corpus-wide)
  embedders.py    sentence-transformers wrapper (+ hashing embedder for offline tests)
  rerankers.py    cross-encoder reranker (+ lexical stand-in for tests)
  retrieval.py    bm25 | dense | hybrid (RRF) | hybrid_rerank, paper-scoped or corpus-wide
  agent.py        LangGraph pipeline: retrieve -> grade -> rewrite -> generate
  llm.py          Anthropic / OpenAI / Ollama behind one interface, + sqlite cache
  evaluation.py   retrieval + end-to-end evaluation, LLM judge, resumable runs
  report.py       results JSON -> RESULTS.md, charts, README splice
  api.py, app.py  FastAPI service, Streamlit demo
tests/            22 unit tests (metrics, BM25, evidence mapping, retrieval, agent loop, API)
```

## Limitations (read before trusting the numbers)

* Qasper is English NLP papers only; text paragraphs only - questions whose evidence is a figure or table are excluded from retrieval metrics.
* Token-F1 under-rates correct abstractive answers; the LLM judge is better but is itself an LLM (use a different judge model than the generator).
* End-to-end results are measured on a random sample (`--n`, seeded); the CIs show how much that matters.
* Exact (numpy) search is used because scoped search touches ~100 chunks; the corpus scope would need an ANN index (FAISS/Qdrant) beyond a few hundred thousand chunks.

See [docs/DESIGN.md](docs/DESIGN.md) for design decisions and ideas for extension.

## Citation

> Pradeep Dasigi, Kyle Lo, Iz Beltagy, Arman Cohan, Noah A. Smith, Matt Gardner. *A Dataset of Information-Seeking Questions and Answers Anchored in Research Papers.* NAACL 2021.

MIT licensed (code). Qasper data: CC BY 4.0.
