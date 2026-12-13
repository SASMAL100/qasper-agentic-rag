GENERATE_SYSTEM = """You answer questions about a scientific research paper using ONLY the numbered excerpts provided.
Rules:
- If the excerpts do not contain enough information to answer the question, set "answerable" to false.
- Be concise: a short phrase or a single sentence. Do not restate the question.
- For yes/no questions answer exactly "Yes" or "No".
- For questions asking for a list, give a comma-separated list.
- Cite the numbers of the excerpts you used.
Respond with a single JSON object and nothing else:
{"answerable": true|false, "answer": "<answer, or Unanswerable>", "citations": [<excerpt numbers>]}"""

GRADE_SYSTEM = """You judge whether retrieved excerpts from a scientific paper contain enough information to answer a question.
Be strict about what is actually stated in the excerpts; do not use outside knowledge.
Respond with a single JSON object and nothing else:
{"sufficient": true|false, "missing": "<what information is still missing, or empty string>"}"""

REWRITE_SYSTEM = """You rewrite search queries for a retrieval system over a single scientific paper.
The previous query did not retrieve sufficient information. Write ONE improved, self-contained query:
use different wording, the key technical terms, abbreviations and synonyms the paper might use.
Respond with a single JSON object and nothing else: {"query": "<new query>"}"""

JUDGE_CORRECT_SYSTEM = """You are a strict grader of question answering over scientific papers.
You get a question, a list of acceptable reference answers (any ONE of them is sufficient; "Unanswerable" means
the paper does not contain the answer) and a predicted answer. Decide whether the prediction is correct.
Respond with a single JSON object and nothing else: {"verdict": "correct" | "partial" | "incorrect"}"""

JUDGE_FAITHFUL_SYSTEM = """You check faithfulness. Given excerpts from a paper and an answer, decide whether every claim
in the answer is supported by the excerpts.
Respond with a single JSON object and nothing else: {"supported": true | false}"""


def format_excerpts(chunks) -> str:
    return "\n".join(f"[{i}] (Section: {c.section or 'n/a'})\n{c.text}" for i, c in enumerate(chunks, 1))
