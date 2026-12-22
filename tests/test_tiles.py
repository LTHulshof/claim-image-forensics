import math

import numpy as np
import pytest
import torch
from PIL import Image

from forensics import probe
from forensics.results import ProbeResult, RunInfo
from stubs import MeanPixelModel, probe_stub

RUN = RunInfo(0.1, "cpu", "fp32", 1.0, "test")


def _result(logits, rows, cols, size, padded=False):
    t = torch.tensor(logits, dtype=torch.float32)
    logit, score = probe.aggregate(t)
    return ProbeResult(score, logit, "AI-generated" if score > 0.5 else "real", len(logits), RUN,
                       tile_logits=[float(v) for v in t], tile_rows=rows, tile_cols=cols,
                       padded=padded, image_size=size)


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
