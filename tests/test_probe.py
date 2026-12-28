import io
import math

import numpy as np
import pytest
import torch
from PIL import Image

from forensics import images, probe
from stubs import MeanPixelModel


def _image(w, h, seed=0):
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 256, (h, w, 3), dtype=np.uint8))


def test_patches_are_non_overlapping_and_remainder_dropped():
    patches = probe.preprocess(_image(700, 400))
    assert patches.shape == (2, 3, 336, 336)  # 400//336=1 row, 700//336=2 cols


def test_patches_match_direct_crops_of_normalised_image():
    img = _image(700, 400)
    patches = probe.preprocess(img)
    full = probe._TRANSFORM(img)
    assert torch.allclose(patches[1], full[:, 0:336, 336:672])


def test_small_image_is_tiled_like_upstream():
    small = _image(100, 50)
    padded = probe.pad_image_repeat(small)
    assert padded.size == (400, 350)
    arr, src = np.array(padded), np.array(small)
    assert np.array_equal(arr[50:100, 300:400], src)
    assert probe.preprocess(small).shape == (1, 3, 336, 336)


def test_large_enough_image_is_not_padded():
    img = _image(336, 336)
    assert probe.pad_image_repeat(img) is img


def test_aggregate_is_sigmoid_of_mean_logit():
    logit, score = probe.aggregate(torch.tensor([1.0, 3.0]))
    assert logit == pytest.approx(2.0)
    assert score == pytest.approx(1 / (1 + math.exp(-2.0)))


def test_aggregate_without_patches_is_neutral():
    assert probe.aggregate(torch.zeros(0)) == (0.0, 0.5)


@pytest.mark.parametrize("patch_batch_size", [1, 3, 8, 64])
def test_patch_batch_size_does_not_change_result(patch_batch_size):
    img = _image(1100, 800, seed=3)  # 2x3 = 6 patches
    reference = probe.ProbeDetector(model=MeanPixelModel(), patch_batch_size=6).predict(img)
    result = probe.ProbeDetector(model=MeanPixelModel(), patch_batch_size=patch_batch_size).predict(img)
    assert result.n_patches == 6
    assert result.score == pytest.approx(reference.score, abs=1e-6)


def test_predict_reports_run_info_and_label():
    result = probe.ProbeDetector(model=MeanPixelModel()).predict(_image(400, 400))
    assert result.run.device == "cpu" and result.run.dtype == "fp32"
    assert result.run.time_s >= 0 and result.run.mem_source == "process_rss_delta"
    assert result.label == ("AI-generated" if result.score > 0.5 else "real")


def test_unavailable_when_weights_missing_regardless_of_gates(permissions, tmp_path):
    detector = probe.ProbeDetector(models_dir=tmp_path)  # gates closed: loading is not gated
    assert not detector.available
    assert "not downloaded" in detector.unavailable_reason
    with pytest.raises(RuntimeError, match="unavailable"):
        detector.predict(_image(400, 400))


def test_load_image_applies_exif_orientation():
    img = _image(40, 20)
    exif = Image.Exif()
    exif[0x0112] = 6  # rotate 90 degrees clockwise
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif)
    loaded = images.load_image(buf.getvalue())
    assert loaded.size == (20, 40) and loaded.mode == "RGB"


def test_load_image_rejects_corrupt_and_unsupported():
    with pytest.raises(images.UnsupportedImage):
        images.load_image(b"not an image")
    buf = io.BytesIO()
    _image(10, 10).save(buf, format="GIF")
    with pytest.raises(images.UnsupportedImage, match="unsupported"):
        images.load_image(buf.getvalue())


def test_state_dict_mismatch_makes_model_unavailable_instead_of_crashing(monkeypatch, tmp_path):
    def broken_load(self, dtype):
        raise RuntimeError("Error(s) in loading state_dict for dino_classifier:\n\tMissing key(s) ...")

    monkeypatch.setattr(probe.ProbeDetector, "_load", broken_load)
    detector = probe.ProbeDetector(models_dir=tmp_path)
    assert not detector.available
    assert detector.unavailable_reason == "model failed to load: Error(s) in loading state_dict for dino_classifier:"


def test_backbone_config_with_custom_code_is_refused(tmp_path):
    from forensics.checkpoints import IntegrityError

    cfg = tmp_path / "config.json"
    cfg.write_text('{"model_type": "dinov2_with_registers", "auto_map": {"AutoModel": "evil.Model"}}')
    with pytest.raises(IntegrityError, match="custom model code"):
        probe.refuse_remote_code(cfg)
    cfg.write_text('{"model_type": "dinov2_with_registers"}')
    probe.refuse_remote_code(cfg)


# --- edge tiles (probe-edge-tiles) -------------------------------------------

def _kinds(tiles):
    from collections import Counter
    return Counter(k for _, _, k in tiles)


@pytest.mark.parametrize("size, rows_cols, edges", [
    ((1008, 672), (2, 3), {}),
    ((1008, 700), (2, 3), {"bottom": 3}),
    ((1600, 1200), (3, 4), {"right": 3, "bottom": 4, "corner": 1}),
    ((4386, 3272), (9, 13), {"right": 9, "bottom": 13, "corner": 1}),
])
def test_edge_tiles_for_the_acceptance_sizes(size, rows_cols, edges):
    rows, cols, _ = probe.tile_grid(*size)
    assert (rows, cols) == rows_cols
    tiles = probe.edge_tiles(*size)
    assert dict(_kinds(tiles)) == edges
    assert probe.coverage_mask(*size, probe.all_tiles(*size)).all()


def test_edge_tile_positions_are_anchored_to_the_edges():
    tiles = probe.edge_tiles(1008, 700)
    assert tiles == [(0, 364, "bottom"), (336, 364, "bottom"), (672, 364, "bottom")]
    tiles = probe.edge_tiles(1600, 1200)
    assert {x for x, _, k in tiles if k == "right"} == {1264}
    assert {y for _, y, k in tiles if k == "bottom"} == {864}
    assert (1264, 864, "corner") in tiles


def test_regular_tiles_cover_only_the_upstream_area():
    mask = probe.coverage_mask(1008, 700, [t for t in probe.all_tiles(1008, 700) if t[2] == "regular"])
    assert mask.mean() == pytest.approx(672 / 700)  # 4% outside the upstream score


def test_random_sizes_are_fully_covered_without_repeats_or_overflow():
    rng = np.random.default_rng(0)
    for width, height in rng.integers(336, 5001, size=(200, 2)):
        width, height = int(width), int(height)
        tiles = probe.all_tiles(width, height)
        positions = [(x, y) for x, y, _ in tiles]
        assert len(positions) == len(set(positions)), (width, height)
        assert all(0 <= x and x + 336 <= width and 0 <= y and y + 336 <= height for x, y in positions)
        assert probe.coverage_mask(width, height, tiles).all(), (width, height)


def test_padded_image_uses_repeat_padding_and_covers_every_original_pixel():
    width, height = 300, 700
    assert probe.tiled_size(width, height) == (600, 700)
    tiles = probe.all_tiles(width, height)
    assert _kinds(tiles) == {"regular": 2, "right": 2, "bottom": 1, "corner": 1}
    assert all(x + 336 <= 600 and y + 336 <= 700 for x, y, _ in tiles)
    assert probe.coverage_mask(width, height, tiles).all()


class _CountingModel(MeanPixelModel):
    def __init__(self):
        super().__init__()
        self.calls = []

    def forward(self, x):
        self.calls.append(x.shape[0])
        return super().forward(x)


def test_score_uses_only_the_regular_tiles_and_edge_tiles_share_the_pass():
    img = _image(1100, 800, seed=4)  # 2x3 regular, remainder on both sides
    model = _CountingModel()
    result = probe.ProbeDetector(model=model, patch_batch_size=4).predict(img)
    with torch.no_grad():
        regular_only = model(probe.preprocess(img)).squeeze(-1)
    assert result.n_patches == 6
    assert result.tile_logits == [float(v) for v in regular_only]
    assert (result.logit, result.score) == probe.aggregate(regular_only)
    assert [k for _, _, k in result.edge_boxes] == ["right", "right", "bottom", "bottom", "bottom", "corner"]
    assert len(result.edge_logits) == 6
    # regular tiles batched as in a regular-only run, then the edge tiles; nothing twice
    assert model.calls[:-1] == [4, 2, 4, 2]


def test_edge_patches_are_the_original_pixels_at_the_edge():
    img = _image(1100, 800, seed=5)
    tensor = probe.normalised(img)
    edges = probe.edge_tiles(*img.size)
    patches = probe.edge_patches(tensor, edges)
    assert torch.equal(patches[0], tensor[:, 0:336, 764:1100])            # right, row 0
    assert torch.equal(patches[-1], tensor[:, 464:800, 764:1100])         # corner
    assert torch.equal(probe.preprocess(img), probe.regular_patches(tensor))


def test_result_metrics_cover_regular_and_edge_tiles():
    result = probe.ProbeDetector(model=MeanPixelModel()).predict(_image(1008, 700, seed=6))
    result.tile_logits = [-3.0] * 6
    result.edge_logits = [-2.0, 4.0, -1.0]
    assert result.max_local_score == pytest.approx(1 / (1 + math.exp(-4.0)))
    assert result.max_tile_score == result.max_local_score
    assert result.max_regular_score == pytest.approx(1 / (1 + math.exp(3.0)))  # edge tiles ignored
    assert (result.tiles_over_05_regular, result.tiles_over_05_edge, result.tiles_over_05) == (0, 1, 1)
    assert result.coverage_pct == pytest.approx(100.0)
    assert result.unanalysed_pct == pytest.approx(100 * 28 / 700)


def test_exact_multiple_has_no_edge_tiles():
    result = probe.ProbeDetector(model=MeanPixelModel()).predict(_image(1008, 672))
    assert result.edge_boxes == [] and result.edge_logits == [] and result.coverage_pct == 100.0
    assert result.max_regular_score == result.max_local_score


def test_max_regular_score_without_tiles_is_zero():
    result = probe.ProbeDetector(model=MeanPixelModel()).predict(_image(1008, 672))
    result.tile_logits, result.edge_logits = [], []
    assert result.max_regular_score == result.max_local_score == 0.0


def test_padded_image_gets_edge_tiles_and_full_coverage():
    result = probe.ProbeDetector(model=MeanPixelModel()).predict(_image(300, 700, seed=7))
    assert result.padded and result.n_patches == 2
    assert len(result.edge_boxes) == 4 and result.coverage_pct == 100.0


# --- pixel weights (probe-weighted-scores) ---------------------------------------

def _sigmoid(x):
    return 1 / (1 + math.exp(-x))


def test_tile_weights_are_the_share_of_new_pixels():
    result = probe.ProbeDetector(model=MeanPixelModel()).predict(_image(1100, 800, seed=8))
    r, b = 1100 - 3 * 336, 800 - 2 * 336                                     # 92, 128
    kinds = [k for _, _, k, _ in result.all_tiles]
    expected = {"regular": 1.0, "right": r / 336, "bottom": b / 336, "corner": r * b / 336 ** 2}
    assert result.tile_weights == pytest.approx([expected[k] for k in kinds])
    assert kinds.count("right") == 2 and kinds.count("bottom") == 3 and kinds.count("corner") == 1
    assert sum(result.tile_weights) == pytest.approx(1100 * 800 / 336 ** 2)


def test_weighted_score_and_average_match_hand_computed_values():
    result = probe.ProbeDetector(model=MeanPixelModel()).predict(_image(1100, 800, seed=9))
    result.tile_logits = [-2.0, -1.0, 0.0, 1.0, 2.0, 3.0]
    result.edge_logits = [4.0, -4.0, 1.0, 2.0, -3.0, 5.0]                  # right x2, bottom x3, corner
    w = [1.0] * 6 + [92 / 336] * 2 + [128 / 336] * 3 + [92 * 128 / 336 ** 2]
    logits = result.tile_logits + result.edge_logits
    mean_logit = sum(a * b for a, b in zip(w, logits)) / sum(w)
    assert result.weighted_score == pytest.approx(_sigmoid(mean_logit))
    assert result.average_tile_probability == pytest.approx(
        sum(a * _sigmoid(b) for a, b in zip(w, logits)) / sum(w))


def test_without_edge_tiles_the_weighted_score_is_the_upstream_score():
    result = probe.ProbeDetector(model=MeanPixelModel()).predict(_image(1008, 672, seed=10))
    assert result.edge_logits == [] and result.tile_weights == [1.0] * 6
    assert result.weighted_score == result.score
    assert result.average_tile_probability == pytest.approx(sum(result.tile_scores) / 6)


def test_padded_image_weights_refer_to_the_padded_image():
    result = probe.ProbeDetector(model=MeanPixelModel()).predict(_image(300, 700, seed=11))
    assert result.padded                                                   # tiled as 600 x 700
    assert sum(result.tile_weights) == pytest.approx(600 * 700 / 336 ** 2)


def test_weighted_values_without_tiles():
    result = probe.ProbeDetector(model=MeanPixelModel()).predict(_image(1008, 672))
    result.tile_logits, result.edge_logits, result.edge_boxes = [], [], []
    assert result.tile_weights == [] and result.weighted_score == 0.5 and result.average_tile_probability == 0.0
