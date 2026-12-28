"""Thin helpers for notebooks/runtool.ipynb: every function calls existing repository code.

Nothing here computes a score, metric or overlay of its own. Each helper returns plain
objects (dicts, DataFrames, PIL images) that a notebook cell displays by ending with them,
so this module needs no IPython and its tests need no kernel.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
from PIL import Image

from forensics import gates, images, overlay, regions, registry, runtime, tiles
from forensics.ui import pct

# --- session: gates, device and models ---------------------------------------


@dataclass
class Session:
    """The loaded state of a notebook: source, settings and one detector per model key."""

    source: str
    settings: registry.Settings
    detectors: dict = field(default_factory=dict)
    unavailable: dict = field(default_factory=dict)
    log: object = print

    @classmethod
    def open(cls, source: str = "public", models=("probe", "dinolizer"), device: str = "auto",
             dtype: str = "fp32", image_batch_size: int = 4, probe_patch_batch_size: int = 8,
             dinolizer_window_batch_size: int = 4, log=print) -> "Session":
        """Go offline, check the gates for `source`, resolve the device, then load `models`.

        A closed gate raises gates.GateClosed before any model is loaded.
        """
        runtime.go_offline()
        gates.require_for_source(source)
        settings = registry.Settings(device=runtime.select_device(device), dtype=dtype,
                                     image_batch_size=image_batch_size,
                                     probe_patch_batch_size=probe_patch_batch_size,
                                     dinolizer_window_batch_size=dinolizer_window_batch_size)
        session = cls(source, settings, log=log)
        log(f"source {source} · device {settings.device} · dtype requested {settings.dtype}")
        session.ensure(models)
        return session

    def ensure(self, models) -> dict:
        """Load the models in `models` that are not loaded yet; return {key: detector} for them."""
        for key in models:
            if key in self.detectors:
                continue
            loaded = registry.build(key, self.settings)
            detector = loaded.detector
            if detector.available:
                self.detectors[key] = detector
                self.unavailable.pop(key, None)
                self.log(f"{key}: loaded in {loaded.load_s:.1f} s · dtype {detector.dtype.name} "
                         f"({detector.dtype.reason})")
            else:
                self.unavailable[key] = detector.unavailable_reason
                self.log(f"{key}: unavailable: {detector.unavailable_reason}")
        return {k: self.detectors[k] for k in models if k in self.detectors}

    def detector(self, key: str):
        if key not in self.detectors:
            reason = self.unavailable.get(key, "not loaded: add it to MODELS and run the setup cell")
            raise RuntimeError(f"{key} unavailable: {reason}")
        return self.detectors[key]

    def close(self) -> None:
        """Free the models (a new Session.open or ensure loads them again)."""
        import gc

        self.detectors.clear()
        gc.collect()


# --- single image ------------------------------------------------------------


def load(path) -> Image.Image:
    """An image file as the app loads it: JPEG or PNG, EXIF orientation applied, RGB."""
    return images.load_image(Path(path).read_bytes())


def probe_metrics(result) -> dict:
    """The PROBE numbers the app shows, under the app's labels."""
    n_tiles = len(result.tile_logits) + len(result.edge_logits)
    return {
        "P(AI-generated)": round(result.score, 4),
        "Label at 0.5": result.label,
        "Highest local AI probability": round(result.max_local_score, 4),
        "Tiles > 0.5": f"{result.tiles_over_05} / {n_tiles}",
        "Coverage": pct(result.coverage_pct),
        "Outside upstream score": pct(result.unanalysed_pct),
        "Pixel-weighted score (whole image)": round(result.weighted_score, 4),
        "Average tile probability (pixel-weighted, incl. edge tiles)": round(result.average_tile_probability, 4),
        "Time (s)": round(result.run.time_s, 2) if result.run else None,
    }


def probe_report(session: Session, image: Image.Image, opacity: float = 0.5,
                 show_outside_upstream: bool = False) -> tuple[dict, Image.Image | None, pd.DataFrame]:
    """(metrics, tile overlay, tile table) for one image, as in the app's PROBE view.

    The overlay is None for a repeat-padded image (smaller than a tile), as in the app.
    """
    result = session.detector("probe").predict(image)
    picture = tiles.tile_overlay(image, image.size, result, opacity, show_outside_upstream)
    return probe_metrics(result), picture, pd.DataFrame(tiles.tile_table(result))


def dinolizer_metrics(result) -> dict:
    """The DinoLizer numbers the app shows, under the app's labels."""
    return {
        "Highest local AI probability": round(result.max_score, 4),
        "Regions": result.n_regions,
        "Largest region": pct(result.largest_region_pct),
        "Area > 0.5": pct(result.area_pct),
        "Area > 0.9": pct(result.area_pct_090),
        "Top-0.1% mean": round(result.top01pct_mean, 4),
        "Time (s)": round(result.run.time_s, 2) if result.run else None,
    }


def dinolizer_report(session: Session, image: Image.Image, kind: str = "heatmap", opacity: float = 0.5,
                     order_by: str = "peak") -> tuple[dict, Image.Image, pd.DataFrame]:
    """(metrics, heatmap or mask overlay, region table) for one image, as in the app's DinoLizer view."""
    result = session.detector("dinolizer").predict(image)
    picture = overlay.overlay(image, result.heatmap, result.mask, kind, opacity)
    return dinolizer_metrics(result), picture, pd.DataFrame(regions.region_table(result.regions, order_by))
