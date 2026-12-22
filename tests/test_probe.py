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
