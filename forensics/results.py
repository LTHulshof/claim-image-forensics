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


@dataclass(frozen=True)
class Region:
    """One 8-connected component of the full-resolution mask; box is [x0, x1) x [y0, y1)."""
    x0: int
    y0: int
    x1: int
    y1: int
    area_px: int
    area_pct: float
    peak: float


@dataclass
class DinolizerResult:
    heatmap: np.ndarray = field(repr=False)  # HxW float32 0-1, original resolution
    mask: np.ndarray = field(repr=False)     # HxW uint8 {0,1}, upstream threshold 0.5
    max_score: float = 0.0                   # highest local AI probability (full resolution)
    mean_score: float = 0.0                  # kept for the CSV; not a detection score
    area_pct: float = 0.0                    # % of pixels > 0.5
    n_windows: int = 0
    run: RunInfo | None = None
    area_pct_090: float = 0.0                # % of pixels > 0.9
    top01pct_mean: float = 0.0               # mean of the top 0.1% of pixels
    regions: list[Region] = field(default_factory=list)  # all components, unfiltered

    @property
    def n_regions(self) -> int:
        return len(self.regions)

    @property
    def largest_region_pct(self) -> float:
        return max((r.area_pct for r in self.regions), default=0.0)


THRESHOLD = 0.5


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    """IoU of two binary masks; 1.0 when both are empty (as upstream metric_localization)."""
    a, b = a.astype(bool), b.astype(bool)
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 1.0
