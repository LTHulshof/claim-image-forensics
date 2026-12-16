"""Heatmap / mask overlays for display."""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

DISPLAY_MAX_SIDE = 1600


def display_size(size: tuple[int, int], max_side: int = DISPLAY_MAX_SIDE) -> tuple[int, int]:
    w, h = size
    scale = min(1.0, max_side / max(w, h))
    return max(1, round(w * scale)), max(1, round(h * scale))


def colorize(heatmap: np.ndarray) -> np.ndarray:
    """0-1 float heatmap -> RGB uint8 (inferno colormap)."""
    scaled = np.clip(heatmap * 255.0, 0, 255).astype(np.uint8)
    return cv2.cvtColor(cv2.applyColorMap(scaled, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)


def overlay(image: Image.Image, heatmap: np.ndarray, mask: np.ndarray, kind: str = "heatmap",
            opacity: float = 0.5, max_side: int = DISPLAY_MAX_SIDE) -> Image.Image:
    """Blend the heatmap (or the binary mask in red) over the image at the given opacity (0-1)."""
    if not 0.0 <= opacity <= 1.0:
        raise ValueError("opacity must be between 0 and 1")
    size = display_size(image.size, max_side)
    base = np.asarray(image.convert("RGB").resize(size, Image.BILINEAR), dtype=np.float32)
    if kind == "heatmap":
        layer = colorize(cv2.resize(heatmap, size, interpolation=cv2.INTER_LINEAR)).astype(np.float32)
        alpha = np.full(base.shape[:2], opacity, dtype=np.float32)
    elif kind == "mask":
        small = cv2.resize(mask.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST)
        layer = np.zeros_like(base)
        layer[..., 0] = 255.0
        alpha = small.astype(np.float32) * opacity
    else:
        raise ValueError("kind must be 'heatmap' or 'mask'")
    blended = base * (1 - alpha[..., None]) + layer * alpha[..., None]
    return Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8))


def heatmap_png(heatmap: np.ndarray) -> Image.Image:
    return Image.fromarray(colorize(heatmap))
