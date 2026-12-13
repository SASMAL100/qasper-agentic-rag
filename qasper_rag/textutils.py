from __future__ import annotations

import re
import string
from collections import Counter
from typing import Iterable, List

_TOKEN = re.compile(r"[a-z0-9]+")
STOPWORDS = frozenset(
    "a an the of in on at to for from by with and or is are was were be been being this that these "
    "those it its as we our they their which what how do does did can could would should not no yes "
    "there than then also such into about used use using paper".split()
)


def tokenize(text: str, stop: bool = True) -> List[str]:
    toks = _TOKEN.findall(text.lower())
    return [t for t in toks if t not in STOPWORDS] if stop else toks


def norm_ws(text: str) -> str:
    return " ".join(text.split())


_PUNCT = set(string.punctuation)


def normalize_answer(s: str) -> str:
    """SQuAD / Qasper-style answer normalisation."""
    s = s.lower()
    s = "".join(ch for ch in s if ch not in _PUNCT)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def token_f1(pred: str, ref: str) -> float:
    p, r = normalize_answer(pred).split(), normalize_answer(ref).split()
    if not p or not r:
        return float(p == r)
    common = Counter(p) & Counter(r)
    n = sum(common.values())
    if n == 0:
        return 0.0
    prec, rec = n / len(p), n / len(r)
    return 2 * prec * rec / (prec + rec)


def qa_f1(pred: str, refs: Iterable[str]) -> float:
    """Max token-F1 over all annotator references (as in the official Qasper evaluator)."""
    refs = list(refs)
    return max((token_f1(pred, r) for r in refs), default=0.0)
