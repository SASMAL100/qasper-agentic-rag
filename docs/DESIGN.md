# Design decisions

**Paragraph-level chunks.** Qasper's gold evidence is whole paragraphs, so a paragraph is the natural unit. Long paragraphs are split with overlap but every sub-chunk keeps the parent `para_key`, so metrics stay comparable if the chunking changes. The section title is prepended to the indexed text (cheap context that helps both BM25 and embeddings).

**Why hybrid + rerank.** Research papers mix semantic questions ("how do they handle noise?") with lexical ones (model names, acronyms, numbers) where BM25 wins. RRF needs no score calibration between the two retrievers. The cross-encoder then reads query and passage jointly, which is more accurate but too slow to run on everything - so it only rescores the fused top-30. Each stage is an ablation row, so its contribution is measured rather than assumed.

**Why an agent loop at all.** Single-shot retrieval fails when the question wording does not match the paper's wording. A grader decides whether the evidence suffices; if not, a rewriter produces a new query using what the grader says is missing. Evidence is accumulated across attempts. The loop is bounded (`max_rewrites`) because every extra step costs latency and money; the evaluation reports LLM calls and latency per pipeline so the trade-off is visible.

**Refusal.** The generator emits `answerable: false` when the excerpts do not support an answer. Qasper's unanswerable questions let us measure refusal precision/recall instead of only hoping the model does not hallucinate.

**Scoped retrieval.** Qasper questions are paper-anchored, so the main evaluation restricts search to the question's paper. A corpus-wide run is included as a diagnostic (PaperHit@k).

**Evaluation hygiene.** No component is trained on Qasper. Choose thresholds/prompts on `dev`, then report the `test` split once. A `random` ranking baseline is included in every retrieval table as the floor (about 24% Hit@5 inside a paper, because papers only have ~60 paragraphs). All pipelines run on the same seeded sample. 95% bootstrap CIs on every headline number. Resumable runs + LLM cache make re-evaluation cheap.

**Testability.** Heavy components sit behind small interfaces (`Embedder`, `Reranker`, `LLM`) with deterministic offline stand-ins, so CI runs the whole pipeline (`make toy`) without downloads or API keys.

## Ideas for extension

* Replace numpy search with Qdrant/FAISS and add metadata filters (year, venue).
* Table/figure evidence (Qasper marks it as `FLOAT SELECTED`) via a multimodal retriever.
* Query decomposition for multi-part questions; self-consistency voting for yes/no.
* Fine-tune the embedder or reranker on Qasper train with the gold evidence as positives (LoRA) and report the gain.
* Add a caching layer / streaming responses to the API.
