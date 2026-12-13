"""Qasper loading, paragraph-level chunking and evaluation-set construction.

Raw Qasper JSON (v0.3): {paper_id: {title, abstract, full_text: [{section_name, paragraphs}],
qas: [{question, question_id, answers: [{answer: {unanswerable, extractive_spans, yes_no,
free_form_answer, evidence, highlighted_evidence}}]}]}}
"""
from __future__ import annotations

import json
import os
import tarfile
import urllib.request
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Dict, Iterator, List, Optional, Tuple

from tqdm import tqdm

from .config import Config
from .textutils import norm_ws

TRAIN_DEV_URL = "https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-train-dev-v0.3.tgz"
TEST_URL = "https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-test-and-evaluator-v0.3.tgz"
SPLIT_FILES = {s: f"qasper-{s}-v0.3.json" for s in ("train", "dev", "test")}
TOY_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "sample", "toy_qasper.json")


# ----------------------------------------------------------------------------- download / load
def _download(url: str, dest: str) -> None:
    with tqdm(unit="B", unit_scale=True, desc=os.path.basename(dest)) as bar:
        def hook(blocks, block_size, total):
            if total > 0:
                bar.total = total
            bar.update(block_size)
        urllib.request.urlretrieve(url, dest, reporthook=hook)


def download_qasper(raw_dir: str, include_test: bool = False) -> None:
    os.makedirs(raw_dir, exist_ok=True)
    jobs = [(TRAIN_DEV_URL, ["train", "dev"])]
    if include_test:
        jobs.append((TEST_URL, ["test"]))
    for url, needed in jobs:
        if all(os.path.exists(os.path.join(raw_dir, SPLIT_FILES[s])) for s in needed):
            continue
        tgz = os.path.join(raw_dir, os.path.basename(url))
        if not os.path.exists(tgz):
            _download(url, tgz)
        with tarfile.open(tgz) as tf:
            for m in tf.getmembers():
                if m.isfile() and m.name.endswith(".json"):
                    m.name = os.path.basename(m.name)  # flatten; also avoids path traversal
                    tf.extract(m, raw_dir)


def resolve_splits(cfg: Config, splits: List[str]) -> List[str]:
    return ["toy"] if cfg.toy else list(splits)


def load_papers(cfg: Config, splits: List[str]) -> Dict[str, dict]:
    if cfg.toy:
        with open(TOY_PATH, encoding="utf-8") as f:
            return json.load(f)
    papers: Dict[str, dict] = {}
    for s in splits:
        path = os.path.join(cfg.raw_dir, SPLIT_FILES[s])
        if not os.path.exists(path):
            raise FileNotFoundError(f"{path} not found. Run:  python -m qasper_rag download"
                                    + (" --include-test" if s == "test" else ""))
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        for pid, p in data.items():
            p["split"] = s
        papers.update(data)
    return papers


# ----------------------------------------------------------------------------- chunking
@dataclass
class Chunk:
    idx: int
    paper_id: str
    title: str
    section: str
    para_key: str  # "<paper_id>|<section_idx>|<paragraph_idx>"  (paragraph-level identity, chunking independent)
    text: str      # raw chunk text (shown to users / LLM)
    ctx: str       # text used for indexing: optional "section. " prefix + text


def iter_paragraphs(paper: dict) -> Iterator[Tuple[int, str, int, str]]:
    """Yields (section_idx, section_name, para_idx, text). The abstract is section 0."""
    sections = [("Abstract", [paper.get("abstract") or ""])]
    for sec in paper.get("full_text") or []:
        sections.append((sec.get("section_name") or "", sec.get("paragraphs") or []))
    for si, (name, paras) in enumerate(sections):
        for pi, text in enumerate(paras):
            text = norm_ws(text or "")
            if len(text.split()) >= 3:
                yield si, name, pi, text


def split_words(text: str, max_words: int, overlap: int) -> List[str]:
    words = text.split()
    if len(words) <= max_words:
        return [text]
    step = max(max_words - overlap, 1)
    out, i = [], 0
    while i < len(words):
        out.append(" ".join(words[i : i + max_words]))
        if i + max_words >= len(words):
            break
        i += step
    return out


def build_chunks(papers: Dict[str, dict], cfg: Config) -> List[Chunk]:
    chunks: List[Chunk] = []
    for pid in sorted(papers):  # sorted => chunks of one paper are contiguous
        p = papers[pid]
        title = p.get("title") or ""
        for si, sec, pi, text in iter_paragraphs(p):
            for part in split_words(text, cfg.max_chunk_words, cfg.chunk_overlap_words):
                ctx = f"{sec}. {part}" if (cfg.section_prefix and sec) else part
                chunks.append(Chunk(len(chunks), pid, title, sec, f"{pid}|{si}|{pi}", part, ctx))
    return chunks


def save_chunks(chunks: List[Chunk], path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")


def load_chunks(path: str) -> List[Chunk]:
    with open(path, encoding="utf-8") as f:
        return [Chunk(**json.loads(line)) for line in f]


# ----------------------------------------------------------------------------- evaluation items
@dataclass
class EvalItem:
    qid: str
    paper_id: str
    question: str
    answer_type: str          # extractive | abstractive | boolean | none
    unanswerable: bool        # majority of annotators
    references: List[str]     # one reference string per annotator
    gold_paras: List[str]     # para_keys of gold evidence (union over annotators, text evidence only)

    @property
    def has_evidence(self) -> bool:
        return (not self.unanswerable) and len(self.gold_paras) > 0


def parse_answer(a: dict) -> Tuple[Optional[str], Optional[str]]:
    """Returns (answer_type, reference_string) following the official Qasper evaluator."""
    if a.get("unanswerable"):
        return "none", "Unanswerable"
    spans = a.get("extractive_spans") or []
    if spans:
        return "extractive", ", ".join(spans)
    free = (a.get("free_form_answer") or "").strip()
    if free:
        return "abstractive", free
    yn = a.get("yes_no")
    if yn is not None:
        return "boolean", "Yes" if yn else "No"
    return None, None


def build_eval(papers: Dict[str, dict]) -> Tuple[List[EvalItem], dict]:
    items: List[EvalItem] = []
    stats = Counter()
    for pid in sorted(papers):
        p = papers[pid]
        # normalised paragraph text -> para_keys (paper-local)
        para_map: Dict[str, List[str]] = {}
        para_list: List[Tuple[str, str]] = []
        for si, _, pi, text in iter_paragraphs(p):
            key = f"{pid}|{si}|{pi}"
            para_map.setdefault(text, []).append(key)
            para_list.append((text, key))
        for qa in p.get("qas") or []:
            types, refs, gold = [], [], []
            for ann in qa.get("answers") or []:
                a = ann["answer"]
                atype, ref = parse_answer(a)
                if atype is None:
                    continue
                types.append(atype)
                refs.append(ref)
                if atype == "none":
                    continue
                for ev in a.get("evidence") or []:
                    ev = norm_ws(ev)
                    if not ev:
                        continue
                    if ev.startswith("FLOAT SELECTED"):  # figure / table evidence: not text-retrievable
                        stats["float_evidence_skipped"] += 1
                        continue
                    if ev in para_map:
                        gold.extend(para_map[ev])
                        stats["evidence_matched"] += 1
                        continue
                    hit = [k for t, k in para_list if ev in t or t in ev]  # fallback: containment
                    if hit:
                        gold.extend(hit)
                        stats["evidence_matched_fuzzy"] += 1
                    else:
                        stats["evidence_unmatched"] += 1
            if not refs:
                stats["questions_without_answer"] += 1
                continue
            n_none = sum(t == "none" for t in types)
            non_none = [t for t in types if t != "none"]
            qtype = Counter(non_none).most_common(1)[0][0] if non_none else "none"
            item = EvalItem(
                qid=qa["question_id"], paper_id=pid, question=qa["question"].strip(), answer_type=qtype,
                unanswerable=n_none * 2 > len(types), references=refs, gold_paras=sorted(set(gold)),
            )
            items.append(item)
            stats["questions"] += 1
            stats[f"type_{qtype}"] += 1
            stats["unanswerable"] += int(item.unanswerable)
            stats["with_evidence"] += int(item.has_evidence)
    return items, dict(stats)
