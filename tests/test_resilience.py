import json

import pytest

from qasper_rag import llm as llm_mod
from qasper_rag.agent import make_pipelines
from qasper_rag.data import build_eval, load_papers
from qasper_rag.evaluation import eval_e2e
from qasper_rag.llm import LLM, MockLLM, QuotaExhausted, ResilientLLM


class Flaky(LLM):
    provider, model = "flaky", "x"

    def __init__(self, fails, exc=lambda: Exception("Error code: 429 - RESOURCE_EXHAUSTED")):
        self.fails, self.exc, self.calls = fails, exc, 0

    def complete(self, task, system, user, max_tokens=512):
        self.calls += 1
        if self.calls <= self.fails:
            raise self.exc()
        return "ok"


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(llm_mod.time, "sleep", lambda s: None)


def test_retries_then_succeeds():
    inner = Flaky(fails=3)
    assert ResilientLLM(inner, rpm=0).complete("t", "s", "u") == "ok" and inner.calls == 4


def test_persistent_429_raises_quota_exhausted():
    with pytest.raises(QuotaExhausted):
        ResilientLLM(Flaky(fails=10**6), rpm=0).complete("t", "s", "u")


def test_other_errors_are_not_swallowed():
    inner = Flaky(fails=1, exc=lambda: ValueError("bad request"))
    with pytest.raises(ValueError):
        ResilientLLM(inner, rpm=0).complete("t", "s", "u")
    assert inner.calls == 1


class QuotaAfter(MockLLM):
    def __init__(self, ok_calls):
        self.left = ok_calls

    def complete(self, task, system, user, max_tokens=512):
        if self.left <= 0:
            raise QuotaExhausted("daily quota")
        self.left -= 1
        return super().complete(task, system, user, max_tokens)


def test_e2e_stops_cleanly_resumes_and_is_paired(toy_system, toy_cfg, tmp_path):
    items, _ = build_eval(load_papers(toy_cfg, ["toy"]))
    out = str(tmp_path / "run")
    pipes = make_pipelines(toy_system.retriever, QuotaAfter(8))
    res, info = eval_e2e(pipes, items, out, n=0, workers=1, judge=None)
    assert info["quota_exhausted"] and info["n_paired"] < info["n_requested"]
    # paired: every pipeline reports the same n
    assert len({m["n"] for m in res.values()}) <= 1
    saved = sum(len(open(f"{out}/{p}.jsonl").read().splitlines()) for p in pipes)
    assert saved > 0

    class Counting(MockLLM):
        calls = 0

        def complete(self, *a, **k):
            Counting.calls += 1
            return super().complete(*a, **k)

    pipes2 = make_pipelines(toy_system.retriever, Counting())
    res2, info2 = eval_e2e(pipes2, items, out, n=0, workers=1, judge=None)
    assert not info2["quota_exhausted"] and info2["n_paired"] == info2["n_requested"] == len(items)
    # finished rows were not recomputed: no duplicate qids per file
    for p in pipes2:
        qids = [json.loads(l)["qid"] for l in open(f"{out}/{p}.jsonl")]
        assert len(qids) == len(set(qids)) == len(items)


def test_empty_results_do_not_crash(toy_system, toy_cfg, tmp_path):
    items, _ = build_eval(load_papers(toy_cfg, ["toy"]))
    pipes = make_pipelines(toy_system.retriever, QuotaAfter(0))
    res, info = eval_e2e(pipes, items, str(tmp_path / "r"), n=0, workers=1)
    assert res == {} and info["n_paired"] == 0 and info["quota_exhausted"]
