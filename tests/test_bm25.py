import numpy as np

from qasper_rag.bm25 import BM25Index

DOCS = ["the cat sat on the mat", "dogs chase cats in the park", "stock markets fell sharply on monday",
        "bm25 is a ranking function used by search engines", "cats and dogs are common pets"]


def test_ranking():
    idx = BM25Index(DOCS)
    sc = idx.scores("cat mat")
    assert int(np.argmax(sc)) == 0
    assert idx.scores("zzzunknown").sum() == 0


def test_range_scoring_matches_full():
    idx = BM25Index(DOCS)
    full = idx.scores("cats dogs")
    part = idx.scores("cats dogs", 1, 4)
    assert np.allclose(full[1:4], part)
