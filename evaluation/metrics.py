"""Image-level and localisation metrics (scikit-learn), with breakdowns."""
from __future__ import annotations

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score, jaccard_score, roc_auc_score

from evaluation.dataset import AI, GENUINE

THRESHOLD = 0.5
AREA_BINS = [(0.0, 1.0, "<1%"), (1.0, 5.0, "1-5%"), (5.0, 20.0, "5-20%"), (20.0, 100.0001, ">20%")]
SCORES = {"probe_score": "PROBE", "dinolizer_max": "DinoLizer max"}


def load_mask(path, size: tuple[int, int]) -> np.ndarray:
    """Ground-truth mask as upstream metric_localization: L, NEAREST resize to image size, > 0."""
    mask = Image.open(path).convert("L")
    if mask.size != size:
        mask = mask.resize(size, Image.NEAREST)
    return (np.asarray(mask) > 0).astype(np.uint8)


def localisation(pred_mask: np.ndarray, gt_mask: np.ndarray) -> dict:
    """Per-image F1 and IoU. Both empty -> IoU 1 (upstream sets NaN IoU to 1) and F1 0."""
    if pred_mask.shape != gt_mask.shape:
        raise ValueError(f"mask shapes differ: {pred_mask.shape} vs {gt_mask.shape}")
    y_true, y_pred = gt_mask.ravel().astype(np.uint8), pred_mask.ravel().astype(np.uint8)
    return {
        "loc_f1": float(f1_score(y_true, y_pred, zero_division=0.0)),
        "loc_iou": float(jaccard_score(y_true, y_pred, zero_division=1.0)),
        "gt_area_pct": float(y_true.mean() * 100.0),
    }


def area_bin(pct) -> str:
    if pct is None or (isinstance(pct, float) and np.isnan(pct)):
        return "no mask"
    for low, high, name in AREA_BINS:
        if low <= pct < high:
            return name
    return ">20%"


def auc(labels, scores) -> float | None:
    """ROC AUC, or None (reported as N/A) when only one class is present."""
    labels, scores = np.asarray(labels), np.asarray(scores, dtype=float)
    keep = ~np.isnan(scores)
    labels, scores = labels[keep], scores[keep]
    if len(np.unique(labels)) < 2:
        return None
    return float(roc_auc_score(labels, scores))


def accuracy(labels, scores) -> float | None:
    labels, scores = np.asarray(labels), np.asarray(scores, dtype=float)
    keep = ~np.isnan(scores)
    if not keep.any():
        return None
    return float(accuracy_score(labels[keep], scores[keep] > THRESHOLD))


def _numeric(df: pd.DataFrame, col: str) -> pd.Series:
    return pd.to_numeric(df[col], errors="coerce") if col in df else pd.Series(np.nan, index=df.index)


def comparisons(df: pd.DataFrame) -> pd.DataFrame:
    """AUC and accuracy at 0.5 for AI vs genuine overall and per category pair."""
    pairs = [("AI (synthetic+edited)", AI, "genuine (original+benign)", GENUINE)]
    pairs += [(a, (a,), g, (g,)) for a in AI for g in GENUINE]
    rows = []
    for pos_name, pos, neg_name, neg in pairs:
        sub = df[df["category"].isin(pos + neg)]
        labels = sub["category"].isin(pos).astype(int)
        for col, name in SCORES.items():
            scores = _numeric(sub, col)
            rows.append({"comparison": f"{pos_name} vs {neg_name}", "model": name,
                         "n_positive": int(labels.sum()), "n_negative": int((1 - labels).sum()),
                         "auc": auc(labels, scores), "accuracy_at_0.5": accuracy(labels, scores)})
    return pd.DataFrame(rows)


def breakdown(df: pd.DataFrame, by: str) -> pd.DataFrame:
    """Per group: counts, score summary, detection rate, AUC vs genuine, F1/IoU, time and memory."""
    genuine = df[df["category"].isin(GENUINE)]
    rows = []
    for group, sub in df.groupby(by, sort=True):
        row = {by: group, "n": len(sub)}
        for col, name in SCORES.items():
            scores = _numeric(sub, col)
            row[f"{name} mean"] = scores.mean()
            row[f"{name} median"] = scores.median()
            row[f"{name} detection rate"] = (scores > THRESHOLD).mean() if scores.notna().any() else None
            if sub["category"].isin(AI).all():
                both = pd.concat([sub, genuine])
                row[f"{name} AUC vs genuine"] = auc(both["category"].isin(AI).astype(int), _numeric(both, col))
            else:
                row[f"{name} AUC vs genuine"] = None
        row["loc F1 mean"] = _numeric(sub, "loc_f1").mean()
        row["loc IoU mean"] = _numeric(sub, "loc_iou").mean()
        row["n with mask"] = int(_numeric(sub, "loc_iou").notna().sum())
        for model in ("probe", "dinolizer"):
            row[f"{model} time_s mean"] = _numeric(sub, f"{model}_time_s").mean()
            row[f"{model} peak_mem_mb max"] = _numeric(sub, f"{model}_peak_mem_mb").max()
        rows.append(row)
    return pd.DataFrame(rows)


def summarise(per_image: pd.DataFrame) -> dict[str, pd.DataFrame]:
    df = per_image.copy()
    df["area_bin"] = [area_bin(v) for v in _numeric(df, "gt_area_pct")]
    return {
        "comparisons": comparisons(df),
        "by_category": breakdown(df, "category"),
        "by_manipulation_type": breakdown(df, "manipulation_type"),
        "by_area": breakdown(df[df["category"] == "edited"], "area_bin") if (df["category"] == "edited").any()
        else pd.DataFrame(),
    }
