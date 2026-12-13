import pytest

from qasper_rag.metrics import bootstrap_ci, refusal_metrics, retrieval_metrics
from qasper_rag.textutils import normalize_answer, qa_f1, token_f1


def test_normalize_and_f1():
    assert normalize_answer("The  Quick, brown fox!") == "quick brown fox"
    assert token_f1("BLEU", "bleu") == 1.0
    assert token_f1("x y z", "z w") == pytest.approx(0.4)
    assert token_f1("x", "y") == 0.0
    assert qa_f1("Yes", ["No", "Yes"]) == 1.0
    assert qa_f1("Unanswerable", ["Unanswerable"]) == 1.0


def test_retrieval_metrics():
    m = retrieval_metrics(["a", "b", "c", "d"], {"c", "z"}, [1, 3, 5])
    assert m["hit@1"] == 0.0 and m["hit@3"] == 1.0
    assert m["recall@3"] == 0.5
    assert m["mrr"] == pytest.approx(1 / 3)
    assert 0 < m["ndcg@10"] < 1
    perfect = retrieval_metrics(["c"], {"c"}, [1])
    assert perfect["ndcg@10"] == 1.0 and perfect["mrr"] == 1.0


def test_refusal_metrics():
    m = refusal_metrics([True, True, False, False], [True, False, True, False])
    assert m["precision"] == 0.5 and m["recall"] == 0.5 and m["f1"] == 0.5 and m["accuracy"] == 0.5


def test_bootstrap_ci_contains_mean():
    vals = [1.0] * 50 + [0.0] * 50
    lo, hi = bootstrap_ci(vals, n_boot=300)
    assert lo < 0.5 < hi
