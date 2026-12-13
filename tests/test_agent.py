import json

from qasper_rag.agent import RAGPipeline
from qasper_rag.llm import LLM, CachedLLM, parse_json


class ScriptedLLM(LLM):
    provider, model = "scripted", "x"

    def __init__(self, grades, gen):
        self.grades, self.gen, self.calls = list(grades), gen, []

    def complete(self, task, system, user, max_tokens=512):
        self.calls.append(task)
        if task == "grade":
            return json.dumps({"sufficient": self.grades.pop(0), "missing": "baseline names"})
        if task == "rewrite":
            return json.dumps({"query": "linear SVM TF-IDF baselines"})
        return self.gen


def test_agent_rewrites_then_answers(toy_system):
    llm = ScriptedLLM([False, True], '{"answerable": true, "answer": "SVM and BiLSTM", "citations": [1]}')
    pipe = RAGPipeline(toy_system.retriever, llm, agentic=True, max_rewrites=2)
    res = pipe.run("What are the baselines?", "P1")
    assert llm.calls == ["grade", "rewrite", "grade", "generate"]
    assert res.answerable and res.answer == "SVM and BiLSTM" and res.llm_calls == 4
    assert [t["step"] for t in res.trace].count("retrieve") == 2
    assert res.citations and set(res.citations) <= set(res.contexts)


def test_agent_stops_at_budget_and_refuses(toy_system):
    llm = ScriptedLLM([False, False, False], '{"answerable": false, "answer": "Unanswerable", "citations": []}')
    res = RAGPipeline(toy_system.retriever, llm, agentic=True, max_rewrites=2).run("How many GPUs?", "P1")
    assert llm.calls.count("rewrite") == 2 and llm.calls[-1] == "generate"
    assert not res.answerable and res.answer == "Unanswerable"


def test_non_agentic_makes_one_call_and_survives_bad_json(toy_system):
    llm = ScriptedLLM([], "I think it is BLEU")
    res = RAGPipeline(toy_system.retriever, llm, method="dense", agentic=False).run("What metric?", "P2")
    assert llm.calls == ["generate"] and res.answerable and res.answer == "I think it is BLEU"


def test_parse_json_and_cache(tmp_path):
    assert parse_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json("no json") is None
    inner = ScriptedLLM([], "hello")
    c = CachedLLM(inner, str(tmp_path / "c.sqlite"))
    assert c.complete("generate", "s", "u") == "hello" and c.complete("generate", "s", "u") == "hello"
    assert inner.calls == ["generate"]  # second call served from cache
