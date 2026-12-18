"""Heatmap / mask overlays for display.

Display only: nothing here feeds back into scores, metrics or evaluation, which
are computed from the full-resolution arrays before any of these steps.
"""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

DISPLAY_MAX_SIDE = 1600
OUTLINE_PX = 2
MASK_RGB = (255, 0, 0)


def display_size(size: tuple[int, int], max_side: int = DISPLAY_MAX_SIDE) -> tuple[int, int]:
    w, h = size
    scale = min(1.0, max_side / max(w, h))
    return max(1, round(w * scale)), max(1, round(h * scale))


def bin_starts(n_in: int, n_out: int) -> np.ndarray:
    """Start index of each of n_out bins over n_in source pixels (n_in >= n_out).

    Starts are strictly increasing and the last bin runs to the end, so every
    source pixel, including the last row/column, falls in exactly one bin.
    """
    if not 1 <= n_out <= n_in:
        raise ValueError(f"cannot max-pool {n_in} pixels into {n_out} bins")
    return np.floor(np.arange(n_out) * (n_in / n_out)).astype(np.intp)


def downscale_max(arr: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Exact max pooling of a 2-D array to (width, height), for any scale factor.

    Each output pixel is the maximum of the source pixels in its bin, so the
    overall maximum, thin structures and single-pixel detections are kept.
    """
    w, h = size
    if arr.shape[:2] == (h, w):
        return arr
    rows = np.maximum.reduceat(arr, bin_starts(arr.shape[0], h), axis=0)
    return np.maximum.reduceat(rows, bin_starts(arr.shape[1], w), axis=1)


def colorize(heatmap: np.ndarray) -> np.ndarray:
    """0-1 float heatmap -> RGB uint8 (inferno colormap)."""
    scaled = np.clip(heatmap * 255.0, 0, 255).astype(np.uint8)
    return cv2.cvtColor(cv2.applyColorMap(scaled, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)


def outline(mask: np.ndarray, thickness: int = OUTLINE_PX) -> np.ndarray:
    """Boolean image of the region borders of a binary mask."""
    binary = (mask > 0).astype(np.uint8)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    lines = np.zeros_like(binary)
    cv2.drawContours(lines, contours, -1, 1, thickness)
    return lines.astype(bool)


def overlay(image: Image.Image, heatmap: np.ndarray, mask: np.ndarray, kind: str = "heatmap",
            opacity: float = 0.5, max_side: int = DISPLAY_MAX_SIDE) -> Image.Image:
    """Blend the heatmap or the binary mask over the image.

    heatmap: per-pixel opacity = opacity x probability, so probability 0 leaves
    the photo unchanged. mask: regions tinted red at `opacity`, with a fully
    opaque outline whenever opacity > 0. Heatmap and mask are max-pooled to the
    display size, so small detections stay visible.
    """
    if not 0.0 <= opacity <= 1.0:
        raise ValueError("opacity must be between 0 and 1")
    if kind not in ("heatmap", "mask"):
        raise ValueError("kind must be 'heatmap' or 'mask'")
    size = display_size(image.size, max_side)
    base = np.asarray(image.convert("RGB").resize(size, Image.BILINEAR), dtype=np.float32)
    if kind == "heatmap":
        heat = np.clip(downscale_max(np.asarray(heatmap, dtype=np.float32), size), 0.0, 1.0)
        layer = colorize(heat).astype(np.float32)
        alpha = heat * opacity
    else:
        small = downscale_max(np.asarray(mask, dtype=np.uint8), size) > 0
        layer = np.empty_like(base)
        layer[...] = MASK_RGB
        alpha = small.astype(np.float32) * opacity
        if opacity > 0:
            alpha[outline(small)] = 1.0
    blended = base * (1 - alpha[..., None]) + layer * alpha[..., None]
    return Image.fromarray(np.clip(np.rint(blended), 0, 255).astype(np.uint8))


def heatmap_png(heatmap: np.ndarray) -> Image.Image:
    return Image.fromarray(colorize(heatmap))
