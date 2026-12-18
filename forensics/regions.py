"""Full-resolution DinoLizer detection metrics, regions and zoomed crops.

Everything is computed from the full-resolution heatmap and mask returned by
DinolizerDetector.predict(), before any display step. Nothing here changes
the heatmap, the mask or the upstream inference.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np
from PIL import Image

from forensics import overlay
from forensics.results import Region

TOP_FRACTION = 0.001   # top 0.1% of pixels
HIGH_THRESHOLD = 0.9
N_CROPS = 6
CROP_PADDING = 0.25
CROP_MIN_SIDE = 128
CROP_MAX_SIDE = 512    # display size of a crop
SORT_KEYS = ("peak", "area")


def top_fraction_mean(heatmap: np.ndarray, fraction: float = TOP_FRACTION) -> float:
    """Mean of the k = max(1, ceil(fraction * pixels)) highest values."""
    flat = np.asarray(heatmap, dtype=np.float32).ravel()
    if flat.size == 0:
        return 0.0
    k = max(1, math.ceil(fraction * flat.size))
    return float(np.partition(flat, flat.size - k)[flat.size - k:].mean(dtype=np.float64))


def detection_metrics(heatmap: np.ndarray, mask: np.ndarray) -> dict:
    """Image-level metrics from the full-resolution heatmap and mask."""
    return {
        "max_score": float(heatmap.max()),
        "area_pct": float(mask.mean() * 100.0),
        "area_pct_090": float((heatmap > HIGH_THRESHOLD).mean() * 100.0),
        "top01pct_mean": top_fraction_mean(heatmap),
    }


def find_regions(mask: np.ndarray, heatmap: np.ndarray) -> list[Region]:
    """Every 8-connected component of the mask (no size filter), in label order."""
    binary = (np.asarray(mask) > 0).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if n <= 1:
        return []
    inside = labels > 0
    peaks = np.full(n, -np.inf, dtype=np.float32)
    np.maximum.at(peaks, labels[inside], np.asarray(heatmap, dtype=np.float32)[inside])
    total = binary.size
    regions = []
    for i in range(1, n):
        x, y, w, h, area = (int(v) for v in stats[i, :5])
        regions.append(Region(x, y, x + w, y + h, area, area / total * 100.0, float(peaks[i])))
    return regions


def order_regions(regions: list[Region], by: str = "peak") -> list[Region]:
    if by == "peak":
        return sorted(regions, key=lambda r: (-r.peak, -r.area_px, r.y0, r.x0))
    if by == "area":
        return sorted(regions, key=lambda r: (-r.area_px, -r.peak, r.y0, r.x0))
    raise ValueError(f"sort key must be one of {SORT_KEYS}")


def crop_selection(regions: list[Region], by: str = "peak", n: int = N_CROPS) -> list[Region]:
    """First n regions in the chosen order; the highest-peak region is always included."""
    selected = order_regions(regions, by)[:n]
    if regions:
        top = order_regions(regions, "peak")[0]
        if top not in selected:
            selected = selected[:n - 1] + [top]
    return selected


def crop_box(region: Region, size: tuple[int, int], padding: float = CROP_PADDING,
             min_side: int = CROP_MIN_SIDE) -> tuple[int, int, int, int]:
    """Region box plus padding, at least min_side square where the image allows, inside the image."""
    width, height = size

    def span(lo: int, hi: int, limit: int) -> tuple[int, int]:
        pad = math.ceil((hi - lo) * padding)
        lo, hi = lo - pad, hi + pad
        if hi - lo < min_side:
            grow = min_side - (hi - lo)
            lo, hi = lo - grow // 2, hi + grow - grow // 2
        if lo < 0:
            lo, hi = 0, hi - lo
        if hi > limit:
            lo, hi = lo - (hi - limit), limit
        return max(lo, 0), min(hi, limit)

    x0, x1 = span(region.x0, region.x1, width)
    y0, y1 = span(region.y0, region.y1, height)
    return x0, y0, x1, y1


@dataclass
class Crop:
    """A zoomed region at crop display size; rendered with any overlay kind and opacity."""
    region: Region
    box: tuple[int, int, int, int]
    image: Image.Image = field(repr=False)
    heatmap: np.ndarray = field(repr=False)
    mask: np.ndarray = field(repr=False)

    def render(self, kind: str, opacity: float) -> Image.Image:
        return overlay.overlay(self.image, self.heatmap, self.mask, kind, opacity, CROP_MAX_SIDE)

    @property
    def caption(self) -> str:
        return caption(self.region)


def caption(region: Region) -> str:
    return f"peak {region.peak:.3f} · {region.area_pct:.3g}% of image"


def make_crops(image: Image.Image, heatmap: np.ndarray, mask: np.ndarray,
               regions: list[Region]) -> list[Crop]:
    """Cut each region from the full-resolution arrays and shrink it to crop display size."""
    crops = []
    for region in regions:
        box = crop_box(region, image.size)
        x0, y0, x1, y1 = box
        size = overlay.display_size((x1 - x0, y1 - y0), CROP_MAX_SIDE)
        crops.append(Crop(
            region, box,
            image.crop(box).resize(size, Image.BILINEAR),
            overlay.downscale_max(np.ascontiguousarray(heatmap[y0:y1, x0:x1], dtype=np.float32), size),
            overlay.downscale_max(np.ascontiguousarray(mask[y0:y1, x0:x1], dtype=np.uint8), size),
        ))
    return crops


def crops_for_both_orders(image: Image.Image, heatmap: np.ndarray, mask: np.ndarray,
                          regions: list[Region], n: int = N_CROPS) -> dict[Region, Crop]:
    """Crops for the union of the peak and area selections (at most 2n), keyed by region."""
    wanted = list(dict.fromkeys(crop_selection(regions, "peak", n) + crop_selection(regions, "area", n)))
    return {crop.region: crop for crop in make_crops(image, heatmap, mask, wanted)}


def region_table(regions: list[Region], by: str = "peak") -> list[dict]:
    return [{"rank": i + 1, "peak": round(r.peak, 4), "area_pct": round(r.area_pct, 4),
             "area_px": r.area_px, "x0": r.x0, "y0": r.y0, "x1": r.x1, "y1": r.y1}
            for i, r in enumerate(order_regions(regions, by))]
