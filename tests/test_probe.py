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
