import math

import numpy as np
import pytest
import torch
from PIL import Image

from forensics import probe
from forensics.results import ProbeResult, RunInfo
from stubs import MeanPixelModel, probe_stub

RUN = RunInfo(0.1, "cpu", "fp32", 1.0, "test")


def _result(logits, rows, cols, size, padded=False, edges=None):
    """A ProbeResult; `edges` gives the edge-tile logits in probe.edge_tiles order."""
    t = torch.tensor(logits, dtype=torch.float32)
    logit, score = probe.aggregate(t)
    boxes = probe.edge_tiles(*size) if edges is not None else []
    assert edges is None or len(edges) == len(boxes)
    return ProbeResult(score, logit, "AI-generated" if score > 0.5 else "real", len(logits), RUN,
                       tile_logits=[float(v) for v in t], tile_rows=rows, tile_cols=cols,
                       padded=padded, image_size=size,
                       edge_logits=[float(v) for v in (edges or [])], edge_boxes=boxes)


def _tiled_image(width, height, seed=0):
    rng = np.random.default_rng(seed)
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    for y in range(0, height, 336):
        for x in range(0, width, 336):
            arr[y:y + 336, x:x + 336] = rng.integers(0, 256, 3)
    return Image.fromarray(arr)


# --- geometry and metrics (R1, R2, R6) --------------------------------------

def test_1008x700_has_2x3_tiles_in_unfold_order_and_4_percent_unanalysed():
    image = _tiled_image(1008, 700)
    result = probe_stub().predict(image)
    assert (result.tile_rows, result.tile_cols, result.padded) == (2, 3, False)
    model = MeanPixelModel()
    for i, logit in enumerate(result.tile_logits):
        r, c = divmod(i, 3)
        crop = image.crop((c * 336, r * 336, (c + 1) * 336, (r + 1) * 336))
        with torch.no_grad():
            expected = float(model(probe.preprocess(crop))[0, 0])
        assert logit == pytest.approx(expected, abs=1e-6)
    assert result.unanalysed_px == (28, 0)
    assert result.unanalysed_pct == pytest.approx(1008 * 28 / (1008 * 700) * 100)
    assert result.unanalysed_pct == pytest.approx(4.0)


def test_one_strong_tile_is_diluted_by_the_mean_but_shown_by_the_max():
    result = _result([5.0] + [-5.0] * 116, 9, 13, (4386, 3272))
    assert result.score == pytest.approx(1 / (1 + math.exp(4.9145)), rel=1e-3)  # ~0.007
    assert result.score < 0.01
    assert result.max_tile_score == pytest.approx(1 / (1 + math.exp(-5)))       # ~0.993
    assert result.tiles_over_05 == 1 and len(result.tile_logits) == 117


def test_large_photo_strips_match_upstream_remainder():
    result = _result([0.0] * 117, 9, 13, (4386, 3272))
    assert result.unanalysed_px == (3272 - 9 * 336, 4386 - 13 * 336) == (248, 18)
    covered = (4386 - 18) * (3272 - 248)
    assert result.unanalysed_pct == pytest.approx((1 - covered / (4386 * 3272)) * 100)


def test_small_image_is_padded_with_nothing_unanalysed():
    result = probe_stub().predict(_tiled_image(300, 200))
    assert result.padded and result.unanalysed_pct == 0.0 and len(result.tile_logits) >= 1


def test_one_short_side_is_padded_but_the_other_can_still_have_a_remainder():
    assert probe.tile_grid(200, 400) == (1, 1, True)
    result = probe_stub().predict(_tiled_image(200, 400))
    assert result.padded and result.unanalysed_px == (400 - 336, 0)


def test_exact_multiple_has_nothing_unanalysed():
    result = probe_stub().predict(_tiled_image(336, 672))
    assert (result.tile_rows, result.tile_cols) == (2, 1) and result.unanalysed_pct == 0.0


@pytest.mark.parametrize("size", [(336, 336), (500, 300), (1000, 750), (337, 1500), (50, 50), (4386, 3272)])
def test_tile_grid_matches_preprocess(size):
    rows, cols, padded = probe.tile_grid(*size)
    assert rows * cols == probe.preprocess(Image.new("RGB", size)).shape[0]
    assert padded == (min(size) < 336)


def test_grid_mismatch_raises(monkeypatch):
    monkeypatch.setattr(probe, "tile_grid", lambda w, h, crop_size=336: (5, 5, False))
    with pytest.raises(RuntimeError, match="does not match"):
        probe_stub().predict(_tiled_image(700, 700))


def test_score_and_logit_unchanged_by_tile_fields():
    image = _tiled_image(1008, 700, seed=3)
    det = probe_stub()
    result = det.predict(image)
    logit, score = probe.aggregate(det.patch_logits(probe.preprocess(image)))
    assert (result.logit, result.score) == (logit, score)
    assert result.n_patches == len(result.tile_logits)


# --- overlay rendering (R4, R5, R6, R7) -------------------------------------

from forensics import overlay, tiles  # noqa: E402

LOGIT_ZERO_PROB = -60.0   # sigmoid(-60) == 0.0 in float32


def _photo(w, h, seed=0):
    return Image.fromarray(np.random.default_rng(seed).integers(0, 256, (h, w, 3), dtype=np.uint8))


@pytest.mark.parametrize("opacity", [0.0, 0.4, 1.0])
def test_probability_zero_tile_interior_is_unchanged(opacity):
    img = _photo(1008, 672)
    result = _result([LOGIT_ZERO_PROB] * 6, 2, 3, img.size)
    out = np.asarray(tiles.tile_overlay(img, img.size, result, opacity))
    ref = np.asarray(img)
    assert np.array_equal(out[2:334, 2:334], ref[2:334, 2:334])
    if opacity == 0.0:
        assert np.array_equal(out, ref)


def test_tile_alpha_follows_opacity_times_probability():
    img = Image.new("RGB", (672, 336), (0, 0, 0))
    result = _result([0.0, 3.0], 1, 2, img.size)   # p = 0.5 and ~0.953
    out = np.asarray(tiles.tile_overlay(img, img.size, result, 0.8)).astype(float)
    for col, p in enumerate(result.tile_scores):
        colour = overlay.colorize(np.array([[p]], dtype=np.float32))[0, 0]
        assert np.allclose(out[150, 150 + col * 336], np.rint(colour * 0.8 * p), atol=1)


def test_outside_upstream_hatched_only_with_toggle():
    w, h = 4386 // 4, 3272 // 4                    # preview at a quarter of the original
    base = Image.new("RGB", (w, h), (200, 200, 200))
    result = _result([LOGIT_ZERO_PROB] * 117, 9, 13, (4386, 3272), edges=[LOGIT_ZERO_PROB] * 23)
    covered_x, covered_y = round(13 * 336 / 4), round(9 * 336 / 4)
    on = np.asarray(tiles.tile_overlay(base, (4386, 3272), result, 0.5, show_outside_upstream=True))
    off = np.asarray(tiles.tile_overlay(base, (4386, 3272), result, 0.5))
    hatched = (on != off).any(axis=-1)
    assert hatched[covered_y + 2:, :].any() and hatched[:covered_y - 2, covered_x + 1:].any()
    assert not hatched[:covered_y, :covered_x].any()                       # never inside the regular tiles
    assert (off[42:covered_y:84, 42:covered_x:84] == 200).all()            # tile centres untouched (p = 0)
    assert tiles.unanalysed_caption(result) == (
        f"bottom 248 px, right 18 px outside the upstream score ({result.unanalysed_pct:.1f}% of the image), "
        "analysed by edge tiles.")


def test_max_heatmap_takes_the_maximum_where_tiles_overlap():
    # 1008 x 700: 2 x 3 regular tiles, 3 bottom edge tiles at y = 364 overlapping row 2
    regular = [-4.0, -4.0, -4.0, -4.0, 2.0, -4.0]
    edges = [1.0, -1.0, 3.0]
    result = _result(regular, 2, 3, (1008, 700), edges=edges)
    heat = tiles.max_heatmap(result, (1008, 700))
    sig = lambda v: np.float32(1 / (1 + math.exp(-v)))  # noqa: E731
    assert not np.isnan(heat).any()                                       # every pixel covered
    assert heat[100, 100] == sig(-4.0) and heat[350, 100] == sig(-4.0)     # above the edge tiles (y < 364)
    assert heat[400, 100] == sig(1.0)                                      # row 2 + bottom edge 1
    assert heat[400, 500] == sig(2.0)                                      # regular 2.0 beats edge -1.0
    assert heat[690, 800] == sig(3.0)                                      # only the bottom edge tile
    assert heat.max() == np.float32(result.max_local_score)
    assert result.max_local_score == pytest.approx(float(sig(3.0)))


def test_heatmap_overlay_colours_the_edge_strip():
    img = Image.new("RGB", (1008, 700), (0, 0, 0))
    result = _result([LOGIT_ZERO_PROB] * 6, 2, 3, img.size, edges=[LOGIT_ZERO_PROB, 4.0, LOGIT_ZERO_PROB])
    out = np.asarray(tiles.tile_overlay(img, img.size, result, 1.0)).astype(int)
    assert out[690, 500].sum() > 0 and out[690, 100].sum() == 0 and out[300, 500].sum() == 0


def test_edge_tile_boundaries_are_dashed():
    img = Image.new("RGB", (1008, 700), (0, 0, 0))
    result = _result([LOGIT_ZERO_PROB] * 6, 2, 3, img.size, edges=[LOGIT_ZERO_PROB] * 3)
    out = np.asarray(tiles.tile_overlay(img, img.size, result, 1.0)).astype(int).sum(axis=-1)
    edge_top = out[364, 1:335] > 0                                         # bottom edge tile's top line
    assert 0.4 < edge_top.mean() < 0.8                                     # dashes, not a solid line
    assert (out[336, 1:1007] > 0).all()                                    # regular boundary stays solid


def test_preview_scaling_places_tile_boundaries():
    base = Image.new("RGB", (504, 336), (0, 0, 0))   # half of 1008 x 672
    result = _result([LOGIT_ZERO_PROB, 5.0, LOGIT_ZERO_PROB, LOGIT_ZERO_PROB, LOGIT_ZERO_PROB, LOGIT_ZERO_PROB],
                     2, 3, (1008, 672))
    out = np.asarray(tiles.tile_overlay(base, (1008, 672), result, 1.0)).astype(int)
    hot = out.sum(axis=-1) > 0
    ys, xs = np.nonzero(hot[1:-1, 1:-1] & ~np.isin(np.arange(1, 503), [168, 336])[None, :]
                        & ~np.isin(np.arange(1, 335), [168])[:, None])
    assert xs.min() + 1 >= 168 and xs.max() + 1 < 336 and ys.max() + 1 < 168


def test_padded_image_has_no_map():
    img = _photo(300, 200)
    result = probe_stub().predict(img)
    assert tiles.tile_overlay(img, img.size, result, 0.5) is None


def test_tile_table_lists_every_tile_with_its_kind_highest_first():
    result = _result([0.0, 4.0, -2.0, 1.0, -1.0, 2.0], 2, 3, (1008, 700), edges=[5.0, -5.0, 0.5])
    table = tiles.tile_table(result)
    assert len(table) == 9
    assert [row["tile"] for row in table] == [7, 2, 6, 4, 9, 1, 5, 3, 8]
    assert table[0] == {"tile": 7, "kind": "bottom", "row": None, "col": None,
                        "x0": 0, "y0": 364, "x1": 336, "y1": 700,
                        "logit": 5.0, "probability": round(1 / (1 + math.exp(-5)), 4),
                        "weight": round(28 / 336, 4)}                         # bottom strip of 28 px
    assert table[1] == {"tile": 2, "kind": "regular", "row": 1, "col": 2, "x0": 336, "y0": 0, "x1": 672, "y1": 336,
                        "logit": 4.0, "probability": round(1 / (1 + math.exp(-4)), 4), "weight": 1.0}


def test_caption_when_everything_is_covered():
    assert tiles.unanalysed_caption(_result([0.0] * 2, 2, 1, (336, 672))) == \
        "Every pixel is inside a regular tile, so the upstream score sees the whole image."


def test_invalid_opacity():
    img = _photo(336, 336)
    with pytest.raises(ValueError):
        tiles.tile_overlay(img, img.size, _result([0.0], 1, 1, img.size), 1.5)


# --- legend and hover chart (probe-tile-legend) ------------------------------

import base64  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402


def _chart_dict(result, base_size, **kw):
    base = Image.new("RGB", base_size, (90, 90, 90))
    return tiles.tile_chart(base, result.image_size, result, 0.5, **kw).to_dict()


def _layer_data(d, i):
    return d["datasets"][d["layer"][i]["data"]["name"]]


def test_legend_underneath_horizontal_with_ticks_and_map_colours():
    d = _chart_dict(_result([0.0] * 6, 2, 3, (1008, 700)), (1008, 700))
    colour = d["layer"][1]["encoding"]["color"]
    assert colour["legend"]["orient"] == "bottom" and colour["legend"]["direction"] == "horizontal"
    assert colour["legend"]["gradientLength"] == d["width"]  # spans the full image width
    assert colour["legend"]["values"] == [0, 0.25, 0.5, 0.75, 1]
    assert colour["scale"]["domain"] == [0, 1]
    expected = overlay.colorize(np.linspace(0, 1, 11, dtype=np.float32).reshape(1, -1))[0]
    assert colour["scale"]["range"] == ["#{:02x}{:02x}{:02x}".format(*rgb) for rgb in expected]


TOOLTIP_FIELDS = ["Probability", "Tiles", "Box (px)"]


def test_hover_cell_in_an_overlap_lists_every_covering_tile_and_its_max():
    # 1008 x 700: bottom edge tiles (y 364-700) overlap regular row 2 (y 336-672)
    result = _result([0.0, 4.0, -2.0, 1.0, -1.0, 2.0], 2, 3, (1008, 700), edges=[3.0, -3.0, 0.5])
    d = _chart_dict(result, (1008, 700))
    cells = _layer_data(d, 1)
    p = lambda v: 1 / (1 + math.exp(-v))  # noqa: E731
    (overlap,) = [c for c in cells if c["Box (px)"] == "x 0–336, y 364–672"]
    assert overlap["Probability"] == round(p(3.0), 4)
    assert overlap["Tiles"] == f"#7 bottom edge {p(3.0):.4f} | #4 regular {p(1.0):.4f}"
    assert overlap["Covering tiles"] == 2
    (only_regular,) = [c for c in cells if c["Box (px)"] == "x 336–672, y 336–364"]
    assert only_regular["Tiles"] == f"#5 regular {p(-1.0):.4f}"
    (only_edge,) = [c for c in cells if c["Box (px)"] == "x 672–1008, y 672–700"]
    assert only_edge["Tiles"] == f"#9 bottom edge {p(0.5):.4f}"
    assert [f["field"] for f in d["layer"][1]["encoding"]["tooltip"]] == TOOLTIP_FIELDS
    assert len(d["layer"]) == 2                                            # nothing left unanalysed


def test_hover_cells_match_the_heatmap_and_tile_the_map_exactly():
    result = _result([0.0] * 12, 3, 4, (1600, 1200), edges=[float(v) for v in range(-4, 4)])
    cells, gaps = tiles.hover_targets(result, (1600, 1200))
    assert gaps == []
    painted = np.zeros((1200, 1600), dtype=int)
    heat = tiles.max_heatmap(result, (1600, 1200))
    for c in cells:
        painted[c["cy0"]:c["cy1"], c["cx0"]:c["cx1"]] += 1
        block = heat[c["cy0"]:c["cy1"], c["cx0"]:c["cx1"]]
        assert np.allclose(block, c["Probability"], atol=5e-5)            # cell value == its heatmap max
    assert (painted == 1).all()                                            # no gaps, no overlaps


def test_results_without_edge_tiles_still_show_the_gaps():
    result = _result([0.0] * 6, 2, 3, (1008, 700))
    cells, gaps = tiles.hover_targets(result, (1008, 700))
    assert len(cells) == 6
    assert [(g["Area"], g["Box (px)"]) for g in gaps] == [(tiles.NOT_ANALYSED, f"x {a}–{b}, y 672–700")
                                                           for a, b in ((0, 336), (336, 672), (672, 1008))]


def test_preview_targets_are_scaled_with_same_values():
    result = _result([0.0, 4.0, -2.0, 1.0, -1.0, 2.0], 2, 3, (1008, 700), edges=[1.0, 2.0, 3.0])
    full = _layer_data(_chart_dict(result, (1008, 700)), 1)
    preview = _layer_data(_chart_dict(result, (504, 350)), 1)
    strip = lambda rows: [{k: v for k, v in r.items() if not k.startswith("c")} for r in rows]  # noqa: E731
    assert strip(full) == strip(preview)
    assert max(t["cx1"] for t in preview) == 504 and max(t["cx1"] for t in full) == 900
    second = next(t for t in preview if t["Box (px)"] == "x 336–672, y 0–336")
    assert (second["cx0"], second["cx1"]) == (168, 336)


def test_background_is_an_embedded_png_at_chart_size_and_nothing_is_fetched():
    result = _result([0.0] * 117, 9, 13, (4386, 3272))
    d = _chart_dict(result, (1600, 1194))
    url = d["layer"][0]["mark"]["url"]
    assert url.startswith("data:image/png;base64,")
    picture = Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1])))
    assert picture.size == (d["width"], d["height"]) == (900, round(1194 * 900 / 1600))
    spec = json.dumps(d)
    assert [u for u in re.findall(r"https?://[^\"]+", spec) if u != d["$schema"]] == []


def test_chart_keeps_aspect_ratio_and_small_images_are_not_upscaled():
    assert tiles.chart_size((4386, 3272)) == (900, round(3272 * 900 / 4386))
    assert tiles.chart_size((700, 500)) == (700, 500)


def test_padded_image_has_no_chart():
    img = _photo(300, 200)
    result = probe_stub().predict(img)
    assert tiles.tile_chart(img, img.size, result, 0.5) is None


def test_background_picture_never_gets_a_tooltip():
    """Regression: Streamlit's chart theme enables tooltips on every mark; the
    background picture must not expose its multi-megabyte data URI as one."""
    d = _chart_dict(_result([0.0] * 6, 2, 3, (1008, 700)), (1008, 700))
    background = d["layer"][0]
    assert background["mark"]["type"] == "image"
    assert background["mark"]["tooltip"] is False
    assert "url" not in background.get("encoding", {})
    assert background["mark"]["url"].startswith("data:image/png;base64,")
    for layer in d["layer"][1:]:
        fields = [t["field"] for t in layer["encoding"]["tooltip"]]
        assert "url" not in fields and all(len(f) < 40 for f in fields)


def test_legend_sits_below_the_picture_and_its_gradient_is_visible():
    """Regression: Streamlit's default autosize 'fit' squeezes the legend into the
    chart height, so it was drawn over the picture; and the gradient inherited the
    hover rectangles' near-zero opacity."""
    d = _chart_dict(_result([0.0] * 6, 2, 3, (1008, 700)), (1008, 700))
    assert d["autosize"] == {"type": "pad", "contains": "padding"}
    legend = d["layer"][1]["encoding"]["color"]["legend"]
    assert legend["gradientOpacity"] == 1
    assert d["layer"][0]["mark"]["height"] == d["height"]  # picture fills exactly the plot area


def test_tile_table_weights_follow_tile_weights():
    result = _result([0.0, 4.0, -2.0, 1.0, -1.0, 2.0], 2, 3, (1008, 700), edges=[5.0, -5.0, 0.5])
    by_tile = {row["tile"]: row["weight"] for row in tiles.tile_table(result)}
    assert [by_tile[i + 1] for i in range(9)] == [round(w, 4) for w in result.tile_weights]
