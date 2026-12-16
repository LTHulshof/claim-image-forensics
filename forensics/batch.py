"""Batch evaluation in chunks of image_batch_size, with in-memory CSV export."""
from __future__ import annotations

import csv
import io
from dataclasses import dataclass, field
from typing import Callable

import cv2
import numpy as np
from PIL import Image

from forensics import overlay
from forensics.images import UnsupportedImage, load_image
from forensics.results import DinolizerResult, ProbeResult

CSV_COLUMNS = [
    "filename", "width", "height",
    "probe_score", "probe_label", "probe_time_s",
    "dinolizer_max", "dinolizer_mean", "dinolizer_area_pct", "dinolizer_time_s",
    "device", "error",
    # appended after the spec's R8 columns (plan adjustment: memory and precision)
    "probe_peak_mem_mb", "dinolizer_peak_mem_mb", "dtype",
]


@dataclass
class BatchItem:
    filename: str
    width: int = 0
    height: int = 0
    probe: ProbeResult | None = None
    dinolizer: DinolizerResult | None = None
    errors: list[str] = field(default_factory=list)
    preview: Image.Image | None = field(default=None, repr=False)        # display-size photo
    preview_heatmap: np.ndarray | None = field(default=None, repr=False)  # display-size, float16
    extra: dict = field(default_factory=dict)                             # e.g. category

    def shrink_arrays(self) -> None:
        """Release full-resolution heatmap and mask (scores stay)."""
        if self.dinolizer is not None:
            self.dinolizer.heatmap = np.empty(0, dtype=np.float32)
            self.dinolizer.mask = np.empty(0, dtype=np.uint8)

    def shrink(self, image: Image.Image) -> None:
        """Keep only display-size copies; drop full-resolution arrays."""
        size = overlay.display_size(image.size)
        self.preview = image.resize(size, Image.BILINEAR)
        if self.dinolizer is not None:
            heat = cv2.resize(self.dinolizer.heatmap, size, interpolation=cv2.INTER_LINEAR)
            self.preview_heatmap = heat.astype(np.float16)
        self.shrink_arrays()


def chunks(seq: list, size: int):
    for start in range(0, len(seq), size):
        yield seq[start:start + size]


def process(files: list[tuple[str, bytes]], detectors: dict, image_batch_size: int = 4,
            on_progress: Callable[[int, int], None] | None = None,
            keep_full_heatmap: bool = False) -> list[BatchItem]:
    """Run every available detector on every file; one failing image never stops the batch."""
    if image_batch_size < 1:
        raise ValueError("image_batch_size must be >= 1")
    items: list[BatchItem] = []
    done = 0
    for chunk in chunks(files, image_batch_size):
        decoded = []
        for name, data in chunk:
            item = BatchItem(name)
            try:
                image = load_image(data)
                item.width, item.height = image.size
            except UnsupportedImage as exc:
                item.errors.append(str(exc))
                image = None
            decoded.append((item, image))
        for key, detector in detectors.items():  # models run sequentially per chunk
            for item, image in decoded:
                if image is None:
                    continue
                try:
                    setattr(item, key, detector.predict(image))
                except Exception as exc:  # report per image, keep going
                    item.errors.append(f"{key}: {type(exc).__name__}: {exc}")
        for item, image in decoded:
            if image is not None and not keep_full_heatmap:
                item.shrink(image)
            items.append(item)
            done += 1
            if on_progress:
                on_progress(done, len(files))
    return items


def _round(value, digits=4):
    return "" if value is None else round(float(value), digits)


def row(item: BatchItem) -> dict:
    p, d = item.probe, item.dinolizer
    runs = [r.run for r in (p, d) if r is not None]
    return {
        "filename": item.filename, "width": item.width or "", "height": item.height or "",
        "probe_score": _round(p and p.score), "probe_label": p.label if p else "",
        "probe_time_s": _round(p and p.run.time_s, 3),
        "dinolizer_max": _round(d and d.max_score), "dinolizer_mean": _round(d and d.mean_score),
        "dinolizer_area_pct": _round(d and d.area_pct, 2), "dinolizer_time_s": _round(d and d.run.time_s, 3),
        "device": ";".join(sorted({r.device for r in runs})), "error": " | ".join(item.errors),
        "probe_peak_mem_mb": _round(p and p.run.peak_mem_mb, 1),
        "dinolizer_peak_mem_mb": _round(d and d.run.peak_mem_mb, 1),
        "dtype": ";".join(sorted({r.dtype for r in runs})),
        **item.extra,
    }


def to_csv(rows: list[dict], columns: list[str] = CSV_COLUMNS) -> bytes:
    extra = [k for k in (rows[0] if rows else {}) if k not in columns]
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=columns + extra, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode("utf-8")
