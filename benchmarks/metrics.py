"""Deterministic IR, QA, Router, and Systems Telemetry metrics."""

from __future__ import annotations

import math
import re
import string
from collections import Counter
from collections.abc import Iterable, Sequence

_ARTICLES_RE = re.compile(r"\b(a|an|the)\b")
_WHITESPACE_RE = re.compile(r"\s+")
_PUNCT_TABLE = str.maketrans("", "", string.punctuation)

_REFUSAL_PHRASES = (
    "i don't have enough information",
    "i do not have enough information",
    "don't have enough information in the provided documents",
    "do not have enough information in the provided documents",
    "does not contain enough information",
    "context does not contain",
    "not mentioned in the provided",
    "no information in the provided",
    "not enough information in the provided",
    "insufficient information",
    "cannot answer this based on the provided",
)


def _dedupe_preserve_order(items: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item and item not in seen:
            seen.add(item)
            out.append(item)
    return out


def recall_at_k(retrieved_ids: Sequence[str], gold_ids: Iterable[str], k: int = 5) -> float:
    """Document-level Recall@K over deduplicated ranked document IDs."""
    if k <= 0:
        raise ValueError("k must be positive")
    gold = {g for g in gold_ids if g}
    if not gold:
        return 0.0
    top_k = _dedupe_preserve_order(retrieved_ids)[:k]
    hits = sum(1 for doc_id in top_k if doc_id in gold)
    return hits / len(gold)


def precision_at_k(retrieved_ids: Sequence[str], gold_ids: Iterable[str], k: int = 5) -> float:
    """Document-level Precision@K over deduplicated ranked document IDs (denominator is k)."""
    if k <= 0:
        raise ValueError("k must be positive")
    gold = {g for g in gold_ids if g}
    if not gold:
        return 0.0
    top_k = _dedupe_preserve_order(retrieved_ids)[:k]
    hits = sum(1 for doc_id in top_k if doc_id in gold)
    return hits / k


def mrr_at_k(retrieved_ids: Sequence[str], gold_ids: Iterable[str], k: int = 5) -> float:
    """Mean Reciprocal Rank @ K over deduplicated ranked document IDs."""
    if k <= 0:
        raise ValueError("k must be positive")
    gold = {g for g in gold_ids if g}
    if not gold:
        return 0.0
    top_k = _dedupe_preserve_order(retrieved_ids)[:k]
    for idx, doc_id in enumerate(top_k):
        if doc_id in gold:
            return 1.0 / (idx + 1)
    return 0.0


def ndcg_at_k(retrieved_ids: Sequence[str], gold_ids: Iterable[str], k: int = 5) -> float:
    """Binary-relevance NDCG@K over deduplicated ranked document IDs."""
    if k <= 0:
        raise ValueError("k must be positive")
    gold = {g for g in gold_ids if g}
    if not gold:
        return 0.0
    top_k = _dedupe_preserve_order(retrieved_ids)[:k]
    dcg = sum(
        1.0 / math.log2(idx + 2)
        for idx, doc_id in enumerate(top_k)
        if doc_id in gold
    )
    ideal_hits = min(len(gold), k)
    idcg = sum(1.0 / math.log2(idx + 2) for idx in range(ideal_hits))
    return (dcg / idcg) if idcg > 0 else 0.0


def evaluate_ir_batch(records: Sequence[dict], k: int = 5) -> dict:
    """Aggregate IR metrics over records having non-empty 'gold_doc_ids' and 'retrieved_doc_ids'."""
    valid = [r for r in records if r.get("gold_doc_ids")]
    if not valid:
        return {
            "count": 0,
            f"recall_at_{k}": 0.0,
            f"precision_at_{k}": 0.0,
            f"mrr_at_{k}": 0.0,
            f"ndcg_at_{k}": 0.0,
        }
    recalls = [recall_at_k(r.get("retrieved_doc_ids", []), r["gold_doc_ids"], k=k) for r in valid]
    precisions = [precision_at_k(r.get("retrieved_doc_ids", []), r["gold_doc_ids"], k=k) for r in valid]
    mrrs = [mrr_at_k(r.get("retrieved_doc_ids", []), r["gold_doc_ids"], k=k) for r in valid]
    ndcgs = [ndcg_at_k(r.get("retrieved_doc_ids", []), r["gold_doc_ids"], k=k) for r in valid]
    n = len(valid)
    return {
        "count": n,
        f"recall_at_{k}": round(sum(recalls) / n, 4),
        f"precision_at_{k}": round(sum(precisions) / n, 4),
        f"mrr_at_{k}": round(sum(mrrs) / n, 4),
        f"ndcg_at_{k}": round(sum(ndcgs) / n, 4),
    }


def normalize_answer(text: str) -> str:
    """Standard SQuAD/HotpotQA text normalization."""
    if not text:
        return ""
    lowered = text.lower()
    no_punct = lowered.translate(_PUNCT_TABLE)
    no_articles = _ARTICLES_RE.sub(" ", no_punct)
    return _WHITESPACE_RE.sub(" ", no_articles).strip()


def exact_match(prediction: str, ground_truth: str) -> float:
    """1.0 if normalized prediction exactly equals normalized ground_truth, else 0.0."""
    return 1.0 if normalize_answer(prediction) == normalize_answer(ground_truth) else 0.0


def contains_match(prediction: str, ground_truth: str) -> float:
    """1.0 if non-empty normalized ground_truth appears inside normalized prediction (excluding refusals)."""
    if is_refusal_response(prediction) and not is_refusal_response(ground_truth):
        return 0.0
    norm_gold = normalize_answer(ground_truth)
    norm_pred = normalize_answer(prediction)
    if not norm_gold:
        return 1.0 if not norm_pred else 0.0
    if not norm_pred:
        return 0.0
    # Use token-boundary matching to avoid false substring hits (e.g. 'no' inside 'knowledge')
    padded_pred = f" {norm_pred} "
    padded_gold = f" {norm_gold} "
    return 1.0 if padded_gold in padded_pred else 0.0


def token_f1(prediction: str, ground_truth: str) -> float:
    """SQuAD/HotpotQA bag-of-words Token F1 score."""
    pred_tokens = normalize_answer(prediction).split()
    gold_tokens = normalize_answer(ground_truth).split()
    if not pred_tokens and not gold_tokens:
        return 1.0
    if not pred_tokens or not gold_tokens:
        return 0.0
    common = sum((Counter(pred_tokens) & Counter(gold_tokens)).values())
    if common == 0:
        return 0.0
    prec = common / len(pred_tokens)
    rec = common / len(gold_tokens)
    return (2.0 * prec * rec) / (prec + rec)


def is_refusal_response(response: str) -> bool:
    """Detect whether the generator obeyed Rule #4 abstention for out-of-scope queries."""
    lowered = (response or "").strip().lower()
    if not lowered:
        return False
    return any(phrase in lowered for phrase in _REFUSAL_PHRASES)


def compute_router_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    labels: tuple[str, str] = ("vector", "graph"),
) -> dict:
    """Compute Accuracy, per-class Precision/Recall/F1, Macro-F1, and 2x2 Confusion Matrix."""
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have equal length")
    total = len(y_true)
    matrix: dict[str, dict[str, int]] = {
        true_lbl: {pred_lbl: 0 for pred_lbl in labels} for true_lbl in labels
    }
    correct = 0
    for t, p in zip(y_true, y_pred, strict=True):
        if t == p:
            correct += 1
        if t in matrix and p in matrix[t]:
            matrix[t][p] += 1

    per_class: dict[str, dict[str, float | int]] = {}
    f1s: list[float] = []
    for lbl in labels:
        tp = matrix[lbl][lbl]
        fp = sum(matrix[other][lbl] for other in labels if other != lbl)
        fn = sum(matrix[lbl][other] for other in labels if other != lbl)
        prec = (tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        rec = (tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        f1s.append(f1)
        per_class[lbl] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "support": sum(matrix[lbl].values()),
        }

    accuracy = (correct / total) if total > 0 else 0.0
    macro_f1 = (sum(f1s) / len(labels)) if labels else 0.0
    return {
        "total": total,
        "correct": correct,
        "accuracy": round(accuracy, 4),
        "macro_f1": round(macro_f1, 4),
        "per_class": per_class,
        "confusion_matrix": matrix,
    }


def _percentile(sorted_vals: Sequence[float], pct: float) -> float:
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    if n == 1:
        return float(sorted_vals[0])
    pos = (pct / 100.0) * (n - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def summarize_distribution(values: Sequence[float], decimals: int = 3) -> dict:
    """Compute count, mean, sample std, min, p50, p95, p99, max."""
    clean = sorted(float(v) for v in values if v is not None)
    n = len(clean)
    if n == 0:
        return {
            "count": 0,
            "mean": 0.0,
            "std": 0.0,
            "min": 0.0,
            "p50": 0.0,
            "p95": 0.0,
            "p99": 0.0,
            "max": 0.0,
        }
    mean = sum(clean) / n
    if n >= 2:
        var = sum((x - mean) ** 2 for x in clean) / (n - 1)
        std = math.sqrt(var)
    else:
        std = 0.0
    return {
        "count": n,
        "mean": round(mean, decimals),
        "std": round(std, decimals),
        "min": round(clean[0], decimals),
        "p50": round(_percentile(clean, 50.0), decimals),
        "p95": round(_percentile(clean, 95.0), decimals),
        "p99": round(_percentile(clean, 99.0), decimals),
        "max": round(clean[-1], decimals),
    }


def compute_graph_entity_coverage(triples: Sequence[dict], gold_titles: Sequence[str]) -> float:
    """Measure fraction of gold supporting entity titles represented in retrieved graph triples."""
    titles = [t.strip().lower() for t in gold_titles if t and t.strip()]
    if not titles:
        return 0.0
    if not triples:
        return 0.0
    triple_text = " ".join(
        f"{tr.get('source', '')} {tr.get('target', '')}".lower() for tr in triples
    )
    hits = 0
    for title in titles:
        # Strip parenthetical disambiguators like "(film)" for entity matching,
        # and require token-boundary matches to prevent substring false positives.
        core = re.sub(r"\s*\([^)]*\)", "", title).strip()
        if re.search(rf"(?<!\w){re.escape(title)}(?!\w)", triple_text):
            hits += 1
        elif core and len(core) >= 2 and re.search(rf"(?<!\w){re.escape(core)}(?!\w)", triple_text):
            hits += 1
    return round(hits / len(titles), 4)
