from __future__ import annotations

import math
from typing import Dict, Iterable, List, Sequence

import numpy as np

from .textutils import qa_f1, token_f1  # re-exported

__all__ = ["qa_f1", "token_f1", "retrieval_metrics", "bootstrap_ci", "summarize", "refusal_metrics"]


def retrieval_metrics(ranked_paras: Sequence[str], gold: Iterable[str], ks: Sequence[int]) -> Dict[str, float]:
    """ranked_paras: para_key of each retrieved chunk, best first (duplicates allowed)."""
    gold = set(gold)
    out: Dict[str, float] = {}
    for k in ks:
        found = len(gold & set(ranked_paras[:k]))
        out[f"hit@{k}"] = float(found > 0)
        out[f"recall@{k}"] = found / len(gold) if gold else 0.0
    out["mrr"] = 0.0
    for i, p in enumerate(ranked_paras):
        if p in gold:
            out["mrr"] = 1.0 / (i + 1)
            break
    seen, dedup = set(), []
    for p in ranked_paras:
        if p not in seen:
            seen.add(p)
            dedup.append(p)
    dcg = sum(1.0 / math.log2(i + 2) for i, p in enumerate(dedup[:10]) if p in gold)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(min(len(gold), 10)))
    out["ndcg@10"] = dcg / idcg if idcg > 0 else 0.0
    return out


def bootstrap_ci(values: Sequence[float], n_boot: int = 1000, alpha: float = 0.05, seed: int = 0):
    v = np.asarray(values, dtype=np.float64)
    if len(v) == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot)
    for b in range(n_boot):
        means[b] = v[rng.integers(0, len(v), len(v))].mean()
    return (float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2)))


def summarize(rows: List[Dict[str, float]], keys: Sequence[str] | None = None, n_boot: int = 1000) -> Dict[str, dict]:
    if not rows:
        return {}
    keys = keys or [k for k, v in rows[0].items() if isinstance(v, (int, float))]
    out = {}
    for k in keys:
        vals = [r[k] for r in rows if r.get(k) is not None]
        if not vals:
            continue
        lo, hi = bootstrap_ci(vals, n_boot=n_boot)
        out[k] = {"mean": float(np.mean(vals)), "ci": [lo, hi], "n": len(vals)}
    return out


def refusal_metrics(gold_unanswerable: Sequence[bool], pred_unanswerable: Sequence[bool]) -> Dict[str, float]:
    tp = sum(g and p for g, p in zip(gold_unanswerable, pred_unanswerable))
    fp = sum((not g) and p for g, p in zip(gold_unanswerable, pred_unanswerable))
    fn = sum(g and (not p) for g, p in zip(gold_unanswerable, pred_unanswerable))
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    n = max(len(gold_unanswerable), 1)
    acc = sum(g == p for g, p in zip(gold_unanswerable, pred_unanswerable)) / n
    return {"precision": prec, "recall": rec, "f1": f1, "accuracy": acc,
            "n_gold_unanswerable": int(sum(gold_unanswerable)), "n_pred_unanswerable": int(sum(pred_unanswerable))}
