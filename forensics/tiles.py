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


def hover_targets(result: ProbeResult, size: tuple[int, int]) -> tuple[list[dict], list[dict]]:
    """(tile targets, unanalysed-strip targets) with boxes in chart pixels of `size`.

    Tile values come from tile_table, so hover and table always agree; tile
    edges are computed as in tile_overlay so targets line up with the drawn grid.
    """
    width, height = size
    xs = _edges(result.tile_cols, result.tile_size, width / result.image_size[0], width)
    ys = _edges(result.tile_rows, result.tile_size, height / result.image_size[1], height)
    tile_targets = []
    for row in sorted(tile_table(result), key=lambda r: r["tile"]):
        r, c = row["row"] - 1, row["col"] - 1
        tile_targets.append({
            "cx0": xs[c], "cx1": xs[c + 1], "cy0": ys[r], "cy1": ys[r + 1],
            "Tile": row["tile"], "Row": row["row"], "Column": row["col"],
            "Probability": row["probability"], "Logit": row["logit"],
            "Box (px)": f"x {row['x0']}–{row['x1']}, y {row['y0']}–{row['y1']}",
        })
    bottom, right = result.unanalysed_px
    strips = []
    if bottom:
        strips.append({"cx0": 0, "cx1": width, "cy0": ys[-1], "cy1": height,
                       "Area": NOT_ANALYSED, "Size": f"bottom {bottom} px of the photo"})
    if right:
        strips.append({"cx0": xs[-1], "cx1": width, "cy0": 0, "cy1": ys[-1],
                       "Area": NOT_ANALYSED, "Size": f"right {right} px of the photo"})
    return tile_targets, strips


def _data_uri(image: Image.Image) -> str:
    import base64
    import io

    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def tile_chart(base: Image.Image, original_size: tuple[int, int], result: ProbeResult, opacity: float,
               show_unanalysed: bool = True, max_width: int = CHART_MAX_WIDTH):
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
                           original_size, result, opacity, show_unanalysed)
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
        tooltip=[alt.Tooltip("Tile:Q"), alt.Tooltip("Row:Q"), alt.Tooltip("Column:Q"),
                 alt.Tooltip("Probability:Q", format=".4f"), alt.Tooltip("Logit:Q", format=".4f"),
                 alt.Tooltip("Box (px):N")],
    )
    layers = [background, tiles_layer]
    if strip_rows:
        layers.append(alt.Chart(pd.DataFrame(strip_rows)).mark_rect(opacity=HOVER_OPACITY, color="#808080").encode(
            **position(), tooltip=[alt.Tooltip("Area:N"), alt.Tooltip("Size:N")]))
    # autosize "pad": the legend is added below the plot area. Streamlit's default
    # ("fit") would squeeze it into `height` and draw it over the picture.
    return (alt.layer(*layers)
            .properties(width=width, height=height, autosize=alt.AutoSizeParams(type="pad", contains="padding"))
            .configure_view(stroke=None).configure_legend(labelFontSize=12, titleFontSize=12))
