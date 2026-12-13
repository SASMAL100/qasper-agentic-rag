import pytest

from qasper_rag.retrieval import METHODS


@pytest.mark.parametrize("method", METHODS)
def test_scoped_search_stays_in_paper(toy_system, method):
    r = toy_system.retriever
    hits = r.search("LibriSpeech hours of training data", paper_id="P4", method=method, k=5)
    assert hits and all(toy_system.chunks[h.idx].paper_id == "P4" for h in hits)


def test_finds_gold_paragraph(toy_system):
    r = toy_system.retriever
    hits = r.search("How many candidates does the reranker rescore?", paper_id="P3", method="hybrid_rerank", k=3)
    assert any("thirty" in toy_system.chunks[h.idx].text for h in hits)


def test_corpus_scope_and_errors(toy_system):
    r = toy_system.retriever
    hits = r.search("word error rate on test-clean", paper_id=None, method="hybrid", k=3)
    assert toy_system.chunks[hits[0].idx].paper_id == "P4"
    with pytest.raises(ValueError):
        r.search("x", paper_id="nope")
    with pytest.raises(ValueError):
        r.search("x", method="magic")
