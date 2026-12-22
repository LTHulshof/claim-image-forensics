"""PROBE tile map: overlay of per-tile AI probabilities and the unanalysed strips.

Display only. Everything is drawn from the tile logits and geometry kept in
ProbeResult; the PROBE score, logit and label are untouched.
"""
from __future__ import annotations

import numpy as np
from PIL import Image

from forensics import overlay
from forensics.results import ProbeResult

GRID_RGB = (128, 128, 128)
GRID_ALPHA = 0.5
WASH_RGB = (128, 128, 128)
WASH_ALPHA = 0.35
HATCH_RGB = (60, 60, 60)
HATCH_ALPHA = 0.8
HATCH_PERIOD = 10   # display pixels between diagonal hatch lines
HATCH_WIDTH = 2


def _edges(n: int, tile: int, scale: float, limit: int) -> list[int]:
    """Display-pixel tile boundaries (n + 1 values), contiguous and inside the image."""
    return [min(limit, round(i * tile * scale)) for i in range(n + 1)]


def tile_boxes(result: ProbeResult) -> list[tuple[int, int, int, int]]:
    """Original-pixel box (x0, y0, x1, y1) of each tile, in tile_logits order."""
    s = result.tile_size
    return [(c * s, r * s, (c + 1) * s, (r + 1) * s)
            for r in range(result.tile_rows) for c in range(result.tile_cols)]


def tile_overlay(base: Image.Image, original_size: tuple[int, int], result: ProbeResult,
                 opacity: float, show_unanalysed: bool = True) -> Image.Image | None:
    """Tiles coloured by probability at opacity x probability, with grid and hatched gaps.

    `base` is the full photo or a smaller preview of it; tile positions are
    scaled from `original_size`. Returns None for repeat-padded images, whose
    tiles contain repeated copies of the photo.
    """
    if not 0.0 <= opacity <= 1.0:
        raise ValueError("opacity must be between 0 and 1")
    if result.padded or not result.tile_logits:
        return None
    base = base.convert("RGB")
    width, height = base.size
    xs = _edges(result.tile_cols, result.tile_size, width / original_size[0], width)
    ys = _edges(result.tile_rows, result.tile_size, height / original_size[1], height)
    out = np.asarray(base, dtype=np.float32).copy()

    scores = np.array(result.tile_scores, dtype=np.float32).reshape(result.tile_rows, result.tile_cols)
    colours = overlay.colorize(scores).astype(np.float32)
    for r in range(result.tile_rows):
        for c in range(result.tile_cols):
            alpha = opacity * float(scores[r, c])
            if alpha:
                block = out[ys[r]:ys[r + 1], xs[c]:xs[c + 1]]
                block[...] = block * (1 - alpha) + colours[r, c] * alpha

    if opacity > 0:
        grid = np.zeros((height, width), dtype=bool)
        for x in xs:
            grid[ys[0]:ys[-1], min(x, width - 1)] = True
        for y in ys:
            grid[min(y, height - 1), xs[0]:xs[-1]] = True
        out[grid] = out[grid] * (1 - GRID_ALPHA) + np.array(GRID_RGB) * GRID_ALPHA

    if show_unanalysed:
        gap = np.ones((height, width), dtype=bool)
        gap[:ys[-1], :xs[-1]] = False
        if gap.any():
            out[gap] = out[gap] * (1 - WASH_ALPHA) + np.array(WASH_RGB) * WASH_ALPHA
            yy, xx = np.mgrid[0:height, 0:width]
            hatch = gap & (((xx + yy) % HATCH_PERIOD) < HATCH_WIDTH)
            out[hatch] = out[hatch] * (1 - HATCH_ALPHA) + np.array(HATCH_RGB) * HATCH_ALPHA
    return Image.fromarray(np.clip(np.rint(out), 0, 255).astype(np.uint8))


def unanalysed_caption(result: ProbeResult) -> str:
    bottom, right = result.unanalysed_px
    parts = [f"bottom {bottom} px" if bottom else "", f"right {right} px" if right else ""]
    parts = [p for p in parts if p]
    if not parts:
        return "Every pixel is inside a tile."
    return f"{', '.join(parts)} not analysed ({result.unanalysed_pct:.1f}% of the image)."


def tile_table(result: ProbeResult) -> list[dict]:
    """Every tile with position, logit and probability, highest probability first."""
    rows = [{"tile": i + 1, "row": i // result.tile_cols + 1, "col": i % result.tile_cols + 1,
             "x0": x0, "y0": y0, "x1": x1, "y1": y1,
             "logit": round(logit, 4), "probability": round(score, 4)}
            for i, ((x0, y0, x1, y1), logit, score)
            in enumerate(zip(tile_boxes(result), result.tile_logits, result.tile_scores))]
    return sorted(rows, key=lambda row: (-row["probability"], row["tile"]))
