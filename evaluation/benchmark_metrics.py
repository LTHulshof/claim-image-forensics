"""Classification metrics for the benchmark evaluation (evaluation.benchmark).

Labels: 1 = AI-generated (positive), 0 = real. A metric that is not defined
for the data (one class only, no predicted positives, ...) is None, never 0.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

FPR_TARGETS = (0.01, 0.05)


def _div(a: float, b: float) -> float | None:
    return float(a / b) if b else None


def confusion(y: np.ndarray, pred: np.ndarray) -> dict[str, int]:
    return {"tp": int(((pred == 1) & (y == 1)).sum()), "fp": int(((pred == 1) & (y == 0)).sum()),
            "tn": int(((pred == 0) & (y == 0)).sum()), "fn": int(((pred == 0) & (y == 1)).sum())}


def threshold_metrics(c: dict[str, int]) -> dict[str, float | None]:
    tp, fp, tn, fn = c["tp"], c["fp"], c["tn"], c["fn"]
    precision, recall = _div(tp, tp + fp), _div(tp, tp + fn)
    specificity = _div(tn, tn + fp)
    if precision is None or recall is None:
        f1 = None
    else:
        f1 = _div(2 * precision * recall, precision + recall) if precision + recall else 0.0
    denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return {
        "accuracy": _div(tp + tn, tp + fp + tn + fn), "precision": precision, "recall": recall, "f1": f1,
        "specificity": specificity, "fpr": _div(fp, fp + tn), "fnr": _div(fn, fn + tp),
        "balanced_accuracy": None if recall is None or specificity is None else (recall + specificity) / 2,
        "mcc": _div(tp * tn - fp * fn, denom),
    }


def recall_at_fpr(y: np.ndarray, s: np.ndarray, target: float) -> float | None:
    """Highest recall (TPR) among thresholds whose false positive rate is at most `target`."""
    if len(np.unique(y)) < 2:
        return None
    fpr, tpr, _ = roc_curve(y, s, drop_intermediate=False)
    return float(tpr[fpr <= target + 1e-12].max())


def best_f1_threshold(y: np.ndarray, s: np.ndarray) -> dict[str, float | None]:
    """The score threshold that maximises F1 on this data (reported, never applied)."""
    if y.sum() == 0:
        return {"threshold": None, "f1": None}
    precision, recall, thresholds = precision_recall_curve(y, s)
    f1 = np.where(precision + recall > 0, 2 * precision * recall / np.maximum(precision + recall, 1e-12), 0.0)[:-1]
    i = int(np.argmax(f1))
    return {"threshold": float(thresholds[i]), "f1": float(f1[i])}


def score_metrics(y: np.ndarray, s: np.ndarray) -> dict[str, float | None]:
    two_classes = len(np.unique(y)) == 2
    out = {
        "roc_auc": float(roc_auc_score(y, s)) if two_classes else None,
        "average_precision": float(average_precision_score(y, s)) if y.sum() else None,
        **{f"recall_at_fpr_{round(t * 100)}pct": recall_at_fpr(y, s, t) for t in FPR_TARGETS},
        "brier": float(np.mean((s - y) ** 2)) if len(y) else None,
        "mean_score_real": float(s[y == 0].mean()) if (y == 0).any() else None,
        "mean_score_ai": float(s[y == 1].mean()) if (y == 1).any() else None,
    }
    best = best_f1_threshold(y, s)
    out["best_f1_threshold"], out["best_f1"] = best["threshold"], best["f1"]
    return out


def evaluate_group(df: pd.DataFrame, threshold: float) -> dict:
    """All metrics for one slice of predictions (columns label, score, error, generator, time_s, peak_mem_mb)."""
    errors = df["error"].fillna("").astype(str).str.len() > 0
    ok = df[~errors]
    y = ok["label"].to_numpy(dtype=int)
    s = ok["score"].to_numpy(dtype=float)
    pred = (s > threshold).astype(int)
    c = confusion(y, pred)
    per_generator = {
        g: {"images": int(len(part)), "recall": _div(int((part["score"] > threshold).sum()), len(part))}
        for g, part in ok[ok["label"] == 1].groupby("generator", sort=True)}
    per_real_source = {
        g: {"images": int(len(part)), "fpr": _div(int((part["score"] > threshold).sum()), len(part))}
        for g, part in ok[ok["label"] == 0].groupby("generator", sort=True)}
    times = ok["time_s"].to_numpy(dtype=float)
    coverage = ok["coverage_pct"].dropna() if "coverage_pct" in ok else pd.Series(dtype=float)
    return {
        "counts": {"images": int(len(df)), "scored": int(len(ok)), "real": int((y == 0).sum()),
                   "ai": int((y == 1).sum()), "errors": int(errors.sum()), **c},
        **threshold_metrics(c),
        **score_metrics(y, s),
        "per_generator": per_generator,
        "per_real_source": per_real_source,
        "time_mean_s": float(times.mean()) if len(times) else None,
        "time_p95_s": float(np.percentile(times, 95)) if len(times) else None,
        "peak_mem_mb": float(ok["peak_mem_mb"].max()) if len(ok) else None,
        "coverage_mean_pct": float(coverage.mean()) if len(coverage) else None,
    }


def summarise(predictions: pd.DataFrame, threshold: float, order: tuple[str, ...],
              aggregations: dict[str, tuple[str, ...]] | None = None) -> dict:
    """{model: {aggregation: {benchmark: metrics, ..., "all": metrics}}} with benchmarks in `order`.

    `aggregations` names each model's image scores (default: one, "score"). An
    aggregation reads column `score_<name>` when the predictions have it, else `score`.
    """
    out = {}
    for model, by_model in predictions.groupby("model", sort=False):
        out[model] = {}
        for agg in (aggregations or {}).get(model, ("score",)):
            column = f"score_{agg}" if f"score_{agg}" in by_model else "score"
            view = by_model.assign(score=by_model[column])
            sets = {b: evaluate_group(view[view["benchmark"] == b], threshold)
                    for b in order if (view["benchmark"] == b).any()}
            sets["all"] = evaluate_group(view, threshold)
            out[model][agg] = sets
    return out
