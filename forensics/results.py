"""Result types shared by the detectors, the UI and the CSV export."""
from __future__ import annotations

import math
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
    score: float          # P(AI-generated), 0-1 (upstream: sigmoid of the mean tile logit)
    logit: float          # mean patch logit
    label: str            # "AI-generated" / "real" at threshold 0.5
    n_patches: int
    run: RunInfo
    # Per-tile logits in upstream unfold order (row-major) and the tile geometry.
    tile_logits: list[float] = field(default_factory=list)
    tile_rows: int = 0
    tile_cols: int = 0
    tile_size: int = 336
    padded: bool = False                       # image repeated to fill a tile (no tile map)
    image_size: tuple[int, int] = (0, 0)       # original (width, height)
    # Edge tiles (our addition): logits and (x, y, kind) in tiled-image pixels,
    # kind "right" / "bottom" / "corner". Never part of score, logit or label.
    edge_logits: list[float] = field(default_factory=list)
    edge_boxes: list[tuple[int, int, str]] = field(default_factory=list)

    @property
    def tile_scores(self) -> list[float]:
        return [_sigmoid(v) for v in self.tile_logits]

    @property
    def edge_scores(self) -> list[float]:
        return [_sigmoid(v) for v in self.edge_logits]

    @property
    def all_tiles(self) -> list[tuple[int, int, str, float]]:
        """(x, y, kind, logit) of every tile: regular in unfold order, then edge tiles."""
        size = self.tile_size
        regular = [(c * size, r * size, "regular", self.tile_logits[r * self.tile_cols + c])
                   for r in range(self.tile_rows) for c in range(self.tile_cols)]
        return regular + [(x, y, k, v) for (x, y, k), v in zip(self.edge_boxes, self.edge_logits)]

    @property
    def max_local_score(self) -> float:
        """Highest local AI probability: sigmoid of the maximum logit over all tiles (our addition)."""
        logits = self.tile_logits + self.edge_logits
        return _sigmoid(max(logits)) if logits else 0.0

    @property
    def max_regular_score(self) -> float:
        """Highest AI probability of the regular (upstream) tiles only: sigmoid of their maximum logit."""
        return _sigmoid(max(self.tile_logits)) if self.tile_logits else 0.0

    @property
    def max_tile_score(self) -> float:
        """Kept for the CSV column probe_max_tile_score; now covers edge tiles too."""
        return self.max_local_score

    @property
    def tiles_over_05_regular(self) -> int:
        return sum(1 for v in self.tile_logits if _sigmoid(v) > THRESHOLD)

    @property
    def tiles_over_05_edge(self) -> int:
        return sum(1 for v in self.edge_logits if _sigmoid(v) > THRESHOLD)

    @property
    def tiles_over_05(self) -> int:
        return self.tiles_over_05_regular + self.tiles_over_05_edge

    @property
    def coverage_pct(self) -> float:
        """Share of original pixels inside at least one tile (regular or edge)."""
        width, height = self.image_size
        if not width or not height:
            return 0.0
        mask = np.zeros((height, width), dtype=bool)
        for x, y, _, _ in self.all_tiles:
            mask[y:y + self.tile_size, x:x + self.tile_size] = True
        return float(mask.mean()) * 100.0

    @property
    def unanalysed_px(self) -> tuple[int, int]:
        """(bottom rows, right columns) of the original image outside every tile."""
        width, height = self.image_size
        return (max(0, height - self.tile_rows * self.tile_size),
                max(0, width - self.tile_cols * self.tile_size))

    @property
    def unanalysed_pct(self) -> float:
        width, height = self.image_size
        if not width or not height:
            return 0.0
        bottom, right = self.unanalysed_px
        covered = (width - right) * (height - bottom)
        return (1 - covered / (width * height)) * 100.0

    # --- pixel weights (our addition): every pixel counts once ------------------

    @property
    def tile_weights(self) -> list[float]:
        """One weight per tile in all_tiles order: the share of its pixels no earlier tile covers.

        Regular 1, right r/size, bottom b/size, corner r*b/size**2, with r and b the right and
        bottom remainders of the tiled image (read from the edge boxes, which are in tiled-image
        pixels, so a padded image needs no special case). The weights add up to the tiled area
        divided by size**2.
        """
        size = self.tile_size
        right = next((x + size - self.tile_cols * size for x, _, k in self.edge_boxes if k == "right"), 0)
        bottom = next((y + size - self.tile_rows * size for _, y, k in self.edge_boxes if k == "bottom"), 0)
        share = {"right": right / size, "bottom": bottom / size, "corner": right * bottom / (size * size)}
        return [1.0] * len(self.tile_logits) + [share[k] for _, _, k in self.edge_boxes]

    @property
    def weighted_score(self) -> float:
        """Pixel-weighted score: sigmoid of the pixel-weighted mean logit over all tiles.

        The upstream score extended to the whole image; equals `score` without edge tiles.
        Information only: score and label stay upstream's.
        """
        if not self.edge_logits:
            # Same definition; return upstream's own value, whose mean is taken in float32.
            return self.score if self.tile_logits else 0.5
        logits = self.tile_logits + self.edge_logits
        weights = self.tile_weights
        return _sigmoid(sum(w * v for w, v in zip(weights, logits)) / sum(weights))

    @property
    def average_tile_probability(self) -> float:
        """Pixel-weighted mean of the tile probabilities over all tiles. Information only."""
        logits = self.tile_logits + self.edge_logits
        if not logits:
            return 0.0
        weights = self.tile_weights
        return sum(w * _sigmoid(v) for w, v in zip(weights, logits)) / sum(weights)


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x)) if x >= 0 else math.exp(x) / (1.0 + math.exp(x))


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
