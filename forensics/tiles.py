"""PROBE tile map: max heatmap of regular and edge tile AI probabilities.

Display only. Everything is drawn from the tile logits and geometry kept in
ProbeResult; the PROBE score, logit and label are untouched.
"""
from __future__ import annotations

import numpy as np
from PIL import Image

from forensics import overlay
from forensics.results import ProbeResult, _sigmoid

GRID_RGB = (128, 128, 128)
GRID_ALPHA = 0.5
EDGE_GRID_ALPHA = 0.8   # dashed edge-tile boundaries
DASH_ON, DASH_PERIOD = 6, 10
HATCH_RGB = (60, 60, 60)
HATCH_ALPHA = 0.35      # light: "outside the upstream score" is information, not a gap
HATCH_PERIOD = 10       # display pixels between diagonal hatch lines
HATCH_WIDTH = 2


def _edges(n: int, tile: int, scale: float, limit: int) -> list[int]:
    """Display-pixel tile boundaries (n + 1 values), contiguous and inside the image."""
    return [min(limit, round(i * tile * scale)) for i in range(n + 1)]


def tile_boxes(result: ProbeResult) -> list[tuple[int, int, int, int]]:
    """Original-pixel box (x0, y0, x1, y1) of each regular tile, in tile_logits order."""
    s = result.tile_size
    return [(c * s, r * s, (c + 1) * s, (r + 1) * s)
            for r in range(result.tile_rows) for c in range(result.tile_cols)]


def display_tiles(result: ProbeResult, size: tuple[int, int]) -> list[dict]:
    """Every tile (regular, then edge) with its box in display pixels of `size`.

    Boundaries are rounded the same way as the regular grid (_edges), so a
    tile's edge and its neighbour's line up exactly.
    """
    width, height = size
    sx, sy = width / result.image_size[0], height / result.image_size[1]
    out = []
    for i, (x, y, kind, logit) in enumerate(result.all_tiles):
        x1, y1 = x + result.tile_size, y + result.tile_size
        out.append({"n": i + 1, "kind": kind, "logit": logit, "p": _sigmoid(logit),
                    "x0": x, "y0": y, "x1": x1, "y1": y1,
                    "dx0": min(width, round(x * sx)), "dx1": min(width, round(x1 * sx)),
                    "dy0": min(height, round(y * sy)), "dy1": min(height, round(y1 * sy))})
    return out


def max_heatmap(result: ProbeResult, size: tuple[int, int]) -> np.ndarray:
    """(height, width) float32: each pixel's maximum probability over the tiles covering it.

    NaN where no tile covers a pixel (only possible for results without edge tiles).
    """
    width, height = size
    heat = np.full((height, width), np.nan, dtype=np.float32)
    for t in display_tiles(result, size):
        block = heat[t["dy0"]:t["dy1"], t["dx0"]:t["dx1"]]
        np.fmax(block, np.float32(t["p"]), out=block)
    return heat


def _box_outline(mask: np.ndarray, x0: int, y0: int, x1: int, y1: int, dashed: bool) -> None:
    height, width = mask.shape
    xr, yb = min(x1, width - 1), min(y1, height - 1)
    xs, ys = np.arange(x0, xr + 1), np.arange(y0, yb + 1)
    if dashed:
        xs, ys = xs[(xs % DASH_PERIOD) < DASH_ON], ys[(ys % DASH_PERIOD) < DASH_ON]
    for y in (y0, yb):
        mask[y, xs] = True
    for x in (x0, xr):
        mask[ys, x] = True


def outside_upstream(result: ProbeResult, size: tuple[int, int]) -> np.ndarray:
    """Display mask of pixels outside every regular tile (ignored by the upstream score)."""
    width, height = size
    gap = np.ones((height, width), dtype=bool)
    gap[:round(result.tile_rows * result.tile_size * height / result.image_size[1]),
        :round(result.tile_cols * result.tile_size * width / result.image_size[0])] = False
    return gap


def tile_overlay(base: Image.Image, original_size: tuple[int, int], result: ProbeResult,
                 opacity: float, show_outside_upstream: bool = False) -> Image.Image | None:
    """The max heatmap at opacity x probability, regular grid solid, edge tiles dashed.

    `base` is the full photo or a smaller preview of it; tile positions are
    scaled from `original_size`. With `show_outside_upstream`, the pixels outside
    every regular tile are lightly hatched. Returns None for repeat-padded
    images, whose tiles contain repeated copies of the photo.
    """
    if not 0.0 <= opacity <= 1.0:
        raise ValueError("opacity must be between 0 and 1")
    if result.padded or not result.tile_logits:
        return None
    base = base.convert("RGB")
    width, height = base.size
    out = np.asarray(base, dtype=np.float32).copy()

    heat = max_heatmap(result, (width, height))
    covered = ~np.isnan(heat)
    values = np.where(covered, heat, 0.0).astype(np.float32)
    alpha = (opacity * values)[..., None]
    out = out * (1 - alpha) + overlay.colorize(values).astype(np.float32) * alpha

    if opacity > 0:
        solid = np.zeros((height, width), dtype=bool)
        dashed = np.zeros((height, width), dtype=bool)
        for t in display_tiles(result, (width, height)):
            _box_outline(dashed if t["kind"] != "regular" else solid,
                         t["dx0"], t["dy0"], t["dx1"], t["dy1"], t["kind"] != "regular")
        dashed &= ~solid
        out[solid] = out[solid] * (1 - GRID_ALPHA) + np.array(GRID_RGB) * GRID_ALPHA
        out[dashed] = out[dashed] * (1 - EDGE_GRID_ALPHA) + np.array(GRID_RGB) * EDGE_GRID_ALPHA

    if show_outside_upstream:
        yy, xx = np.mgrid[0:height, 0:width]
        hatch = outside_upstream(result, (width, height)) & (((xx + yy) % HATCH_PERIOD) < HATCH_WIDTH)
        out[hatch] = out[hatch] * (1 - HATCH_ALPHA) + np.array(HATCH_RGB) * HATCH_ALPHA
    return Image.fromarray(np.clip(np.rint(out), 0, 255).astype(np.uint8))


def unanalysed_caption(result: ProbeResult) -> str:
    """Which pixels the upstream score ignores, and that edge tiles analyse them."""
    bottom, right = result.unanalysed_px
    parts = [f"bottom {bottom} px" if bottom else "", f"right {right} px" if right else ""]
    parts = [p for p in parts if p]
    if not parts:
        return "Every pixel is inside a regular tile, so the upstream score sees the whole image."
    covered = "analysed by edge tiles" if result.edge_logits else "not analysed"
    return (f"{', '.join(parts)} outside the upstream score ({result.unanalysed_pct:.1f}% of the image), "
            f"{covered}.")


def tile_table(result: ProbeResult) -> list[dict]:
    """Every tile (regular and edge) with kind, position, logit, probability and weight, highest first.

    Tile numbers follow ProbeResult.all_tiles: regular tiles in unfold order, then edge tiles.
    Row and column are given for regular tiles only.
    """
    size, cols = result.tile_size, result.tile_cols
    rows = []
    for i, ((x, y, kind, logit), weight) in enumerate(zip(result.all_tiles, result.tile_weights)):
        regular = kind == "regular"
        rows.append({"tile": i + 1, "kind": kind,
                     "row": i // cols + 1 if regular else None, "col": i % cols + 1 if regular else None,
                     "x0": x, "y0": y, "x1": x + size, "y1": y + size,
                     "logit": round(logit, 4), "probability": round(_sigmoid(logit), 4),
                     "weight": round(weight, 4)})
    return sorted(rows, key=lambda row: (-row["probability"], row["tile"]))


# --- interactive chart: legend and hover (probe-tile-legend) -----------------

CHART_MAX_WIDTH = 900
LEGEND_VALUES = [0, 0.25, 0.5, 0.75, 1]
LEGEND_STOPS = 11
NOT_ANALYSED = "Not analysed (outside every PROBE tile)"
HOVER_OPACITY = 0.001   # invisible, but still picked up by the pointer


def chart_size(base_size: tuple[int, int], max_width: int = CHART_MAX_WIDTH) -> tuple[int, int]:
    width, height = base_size
    w = min(width, max_width)
    return w, max(1, round(height * w / width))


def legend_colours(stops: int = LEGEND_STOPS) -> list[str]:
    """Hex colours of overlay.colorize at evenly spaced probabilities 0..1 (the map's own scale)."""
    values = np.linspace(0.0, 1.0, stops, dtype=np.float32).reshape(1, -1)
    return ["#{:02x}{:02x}{:02x}".format(*rgb) for rgb in overlay.colorize(values)[0]]


KIND_LABELS = {"regular": "regular", "right": "right edge", "bottom": "bottom edge", "corner": "corner edge"}


def _cell_edges(values: set[int], limit: int) -> list[int]:
    return sorted(v for v in values | {0, limit} if 0 <= v <= limit)


def hover_targets(result: ProbeResult, size: tuple[int, int]) -> tuple[list[dict], list[dict]]:
    """(cells, gaps) with boxes in chart pixels of `size`.

    The photo is split into cells along every tile boundary (regular and edge),
    in original pixels, so each cell is covered by a fixed set of tiles. A cell's
    value is the maximum probability of those tiles, as in max_heatmap, and its
    "Tiles" text lists each one with number, kind and probability (values as in
    tile_table). Gaps are cells no tile covers: only results without edge tiles.
    """
    width, height = size
    img_w, img_h = result.image_size
    sx, sy = width / img_w, height / img_h
    boxes = display_tiles(result, size)
    xs = _cell_edges({min(img_w, v) for t in boxes for v in (t["x0"], t["x1"])}, img_w)
    ys = _cell_edges({min(img_h, v) for t in boxes for v in (t["y0"], t["y1"])}, img_h)
    cells, gaps = [], []
    for y0, y1 in zip(ys, ys[1:]):
        for x0, x1 in zip(xs, xs[1:]):
            box = {"cx0": min(width, round(x0 * sx)), "cx1": min(width, round(x1 * sx)),
                   "cy0": min(height, round(y0 * sy)), "cy1": min(height, round(y1 * sy)),
                   "Box (px)": f"x {x0}–{x1}, y {y0}–{y1}"}
            if box["cx0"] == box["cx1"] or box["cy0"] == box["cy1"]:
                continue   # thinner than a display pixel in a preview
            covering = sorted((t for t in boxes if t["x0"] <= x0 and x1 <= t["x1"] and t["y0"] <= y0 and y1 <= t["y1"]),
                              key=lambda t: (-t["p"], t["n"]))
            if not covering:
                gaps.append({**box, "Area": NOT_ANALYSED})
                continue
            cells.append({**box, "Probability": round(covering[0]["p"], 4),
                          "Tiles": " | ".join(f"#{t['n']} {KIND_LABELS[t['kind']]} {t['p']:.4f}" for t in covering),
                          "Covering tiles": len(covering)})
    return cells, gaps


def _data_uri(image: Image.Image) -> str:
    import base64
    import io

    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def tile_chart(base: Image.Image, original_size: tuple[int, int], result: ProbeResult, opacity: float,
               show_outside_upstream: bool = False, max_width: int = CHART_MAX_WIDTH):
    """Layered Vega-Lite chart: the tile_overlay picture, hover targets and a colour legend.

    Returns None for repeat-padded images (no tile map). Fully offline: the
    picture is embedded as a data URI.
    """
    import altair as alt
    import pandas as pd

    if result.padded or not result.tile_logits:
        return None
    width, height = chart_size(base.size, max_width)
    picture = tile_overlay(base.convert("RGB").resize((width, height), Image.BILINEAR),
                           original_size, result, opacity, show_outside_upstream)
    tile_rows, strip_rows = hover_targets(result, (width, height))
    x_scale = alt.Scale(domain=[0, width], nice=False, zero=False)
    y_scale = alt.Scale(domain=[0, height], nice=False, zero=False, reverse=True)

    def position():
        return {"x": alt.X("cx0:Q", scale=x_scale, axis=None), "x2": "cx1:Q",
                "y": alt.Y("cy0:Q", scale=y_scale, axis=None), "y2": "cy1:Q"}

    # The picture is a mark property, not a data field, and its tooltip is off:
    # Streamlit's chart theme enables tooltips on every mark, which would try to
    # show the multi-megabyte data URI and hang the browser.
    background = alt.Chart(pd.DataFrame([{"x": 0, "y": 0}])).mark_image(
        url=_data_uri(picture), width=width, height=height, align="left", baseline="top", tooltip=False,
    ).encode(x=alt.X("x:Q", scale=x_scale, axis=None), y=alt.Y("y:Q", scale=y_scale, axis=None))
    tiles_layer = alt.Chart(pd.DataFrame(tile_rows)).mark_rect(opacity=HOVER_OPACITY).encode(
        **position(),
        color=alt.Color("Probability:Q", title="AI probability",
                        scale=alt.Scale(domain=[0, 1], range=legend_colours()),
                        legend=alt.Legend(orient="bottom", direction="horizontal", values=LEGEND_VALUES,
                                          format=".2f", gradientLength=width, gradientThickness=14,
                                          gradientOpacity=1, titleOrient="top", titleAnchor="start")),
        tooltip=[alt.Tooltip("Probability:Q", title="AI probability (max)", format=".4f"),
                 alt.Tooltip("Tiles:N", title="Covering tiles (#, kind, probability)"),
                 alt.Tooltip("Box (px):N")],
    )
    layers = [background, tiles_layer]
    if strip_rows:
        layers.append(alt.Chart(pd.DataFrame(strip_rows)).mark_rect(opacity=HOVER_OPACITY, color="#808080").encode(
            **position(), tooltip=[alt.Tooltip("Area:N"), alt.Tooltip("Box (px):N")]))
    # autosize "pad": the legend is added below the plot area. Streamlit's default
    # ("fit") would squeeze it into `height` and draw it over the picture.
    return (alt.layer(*layers)
            .properties(width=width, height=height, autosize=alt.AutoSizeParams(type="pad", contains="padding"))
            .configure_view(stroke=None).configure_legend(labelFontSize=12, titleFontSize=12))
