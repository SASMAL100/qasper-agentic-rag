## Results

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
