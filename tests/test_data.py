from qasper_rag.config import Config
from qasper_rag.data import build_chunks, build_eval, load_papers, parse_answer, split_words


def test_split_words_overlap():
    text = " ".join(f"w{i}" for i in range(100))
    parts = split_words(text, 40, 10)
    assert len(parts) == 3 and parts[0].split()[-10:] == parts[1].split()[:10]
    assert split_words("short text here", 40, 10) == ["short text here"]


def test_parse_answer_types():
    assert parse_answer({"unanswerable": True})[0] == "none"
    assert parse_answer({"extractive_spans": ["a", "b"]}) == ("extractive", "a, b")
    assert parse_answer({"free_form_answer": "xyz"}) == ("abstractive", "xyz")
    assert parse_answer({"yes_no": False}) == ("boolean", "No")
    assert parse_answer({"yes_no": None}) == (None, None)


def test_eval_set_and_gold_paragraphs():
    cfg = Config(toy=True)
    papers = load_papers(cfg, ["toy"])
    items, stats = build_eval(papers)
    assert stats["questions"] == 21 and stats.get("evidence_unmatched", 0) == 0
    by_id = {i.qid: i for i in items}
    assert by_id["p1q5"].unanswerable and not by_id["p1q5"].has_evidence
    q = by_id["p2q1"]
    assert q.has_evidence and q.gold_paras[0].startswith("P2|")
    chunks = build_chunks(papers, cfg)
    assert q.gold_paras[0] in {c.para_key for c in chunks}
    # chunks of a paper are contiguous
    seen, last = set(), None
    for c in chunks:
        if c.paper_id != last:
            assert c.paper_id not in seen
            seen.add(c.paper_id)
            last = c.paper_id


def test_float_and_majority_logic():
    paper = {"T": {"title": "t", "abstract": "an abstract with words", "full_text": [
        {"section_name": "S", "paragraphs": ["first paragraph text here", "second paragraph text here"]}],
        "qas": [{"question": "q?", "question_id": "x", "answers": [
            {"answer": {"unanswerable": True, "extractive_spans": [], "yes_no": None, "free_form_answer": "", "evidence": []}},
            {"answer": {"unanswerable": True, "extractive_spans": [], "yes_no": None, "free_form_answer": "", "evidence": []}},
            {"answer": {"unanswerable": False, "extractive_spans": ["x"], "yes_no": None, "free_form_answer": "",
                        "evidence": ["FLOAT SELECTED: Table 1", "second paragraph text here"]}}]}]}}
    items, stats = build_eval(paper)
    assert items[0].unanswerable is True            # 2 of 3 annotators
    assert stats["float_evidence_skipped"] == 1
    assert items[0].gold_paras == ["T|1|1"]
