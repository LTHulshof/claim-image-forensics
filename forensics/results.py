"""Result types shared by the detectors, the UI and the CSV export."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class RunInfo:
    time_s: float
    device: str
    dtype: str
    peak_mem_mb: float
    mem_source: str


@dataclass
class ProbeResult:
    score: float          # P(AI-generated), 0-1
    logit: float          # mean patch logit
    label: str            # "AI-generated" / "real" at threshold 0.5
    n_patches: int
    run: RunInfo


@dataclass
class DinolizerResult:
    heatmap: np.ndarray = field(repr=False)  # HxW float32 0-1, original resolution
    mask: np.ndarray = field(repr=False)     # HxW uint8 {0,1}, upstream threshold 0.5
    max_score: float = 0.0
    mean_score: float = 0.0
    area_pct: float = 0.0
    n_windows: int = 0
    run: RunInfo | None = None


THRESHOLD = 0.5


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    """IoU of two binary masks; 1.0 when both are empty (as upstream metric_localization)."""
    a, b = a.astype(bool), b.astype(bool)
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 1.0
