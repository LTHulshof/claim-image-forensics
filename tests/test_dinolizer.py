import numpy as np
import pytest
import torch
import torch.nn as nn
import torchvision.transforms.v2 as T
from PIL import Image

from forensics import dinolizer as dl
from stubs import BrightRegionModel


def upstream_window_coords(W, H, window=504, stride=128):
    """Literal port of the crop selection loop in upstream test.py (for comparison)."""
    out = []
    for i in range((W - window) // stride + 2):
        for j in range((H - window) // stride + 2):
            if i * stride + window >= W and (i - 1) * stride + window != W:
                if j * stride + window >= H and (j - 1) * stride + window != H:
                    out.append((W - window, H - window, W, H))
                elif (j - 1) * stride + window < H:
                    out.append((W - window, j * stride, W, j * stride + window))
            elif (i - 1) * stride + window < W:
                if j * stride + window >= H and (j - 1) * stride + window != H:
                    out.append((i * stride, H - window, i * stride + window, H))
                elif (j - 1) * stride + window < H:
                    out.append((i * stride, j * stride, i * stride + window, j * stride + window))
    return out


@pytest.mark.parametrize("size", [(504, 504), (505, 504), (632, 632), (1000, 750), (1016, 1016),
                                  (4032, 3024), (760, 504), (504, 1900), (777, 1333)])
def test_window_coords_match_upstream_loop(size):
    assert dl.window_coords(*size) == upstream_window_coords(*size)


@pytest.mark.parametrize("size", [(504, 504), (1000, 750), (4032, 3024), (777, 1333)])
def test_windows_cover_every_pixel_and_stay_inside(size):
    w, h = size
    weights = np.zeros((h, w))
    for x0, y0, x1, y1 in dl.window_coords(w, h):
        assert 0 <= x0 and 0 <= y0 and x1 <= w and y1 <= h and x1 - x0 == 504 and y1 - y0 == 504
        weights[y0:y1, x0:x1] += 1
    assert weights.min() >= 1


@pytest.mark.parametrize("size,expected", [
    ((504, 504), (504, 504)),          # large enough: unchanged
    ((4032, 3024), (4032, 3024)),
    ((300, 200), (1244, 830)),         # area ~1016^2, aspect kept
    ((2000, 300), (3364, 504)),        # min side forced to 504
])
def test_processing_size_follows_upstream_rule(size, expected):
    assert dl.processing_size(*size) == expected


def upstream_resize(w, h):
    """Literal port of the resize block in upstream test.py."""
    if w < 504 or h < 504:
        scale = (1016 * 1016 / float(w * h)) ** 0.5
        new_w, new_h = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
        if new_w < 504 or new_h < 504:
            s = max(504 / new_w, 504 / new_h)
            new_w, new_h = int(round(new_w * s)), int(round(new_h * s))
        return new_w, new_h
    return w, h


@pytest.mark.parametrize("size", [(1, 1), (100, 2000), (503, 504), (300, 200), (2000, 300), (640, 480)])
def test_processing_size_matches_upstream_port(size):
    assert dl.processing_size(*size) == upstream_resize(*size)


@pytest.mark.filterwarnings("ignore:The transform `ToTensor\\(\\)` is deprecated")
def test_default_transform_equals_upstream_resnet_norm():
    img = Image.fromarray(np.random.default_rng(0).integers(0, 256, (504, 504, 3), dtype=np.uint8))
    upstream = T.Compose([T.ToTensor(), T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])
    assert torch.allclose(dl.default_transform(img), upstream(img), atol=1e-6)


def test_probability_map_averages_then_softmaxes():
    logit_sum = np.zeros((2, 2, 3), dtype=np.float32)
    logit_sum[0, 0] = [0, 0, 4.0]       # one window: strongly class 2
    logit_sum[1, 1] = [0, 0, 8.0]       # two windows summed: average 4.0
    weights = np.array([[1, 1], [1, 2]], dtype=np.float32)
    prob = dl.probability_map(logit_sum, weights)
    expected = np.exp(4) / (2 + np.exp(4))
    assert prob[0, 0] == pytest.approx(expected) and prob[1, 1] == pytest.approx(expected)
    assert prob[0, 1] == pytest.approx(1 / 3)


def _half_bright(w, h):
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    arr[:, : w // 2] = 255
    return Image.fromarray(arr)


def test_heatmap_localises_and_mask_thresholds():
    result = dl.DinolizerDetector(model=BrightRegionModel()).predict(_half_bright(1000, 750))
    assert result.heatmap.shape == (750, 1000) and result.mask.shape == (750, 1000)
    assert result.heatmap[:, :400].mean() > 0.9 and result.heatmap[:, 600:].mean() < 0.1
    assert set(np.unique(result.mask)) <= {0, 1}
    assert result.area_pct == pytest.approx(50, abs=5)
    assert result.max_score <= 1 and result.n_windows == len(dl.window_coords(1000, 750))


def test_result_carries_full_resolution_metrics_and_regions():
    from forensics import regions

    det = dl.DinolizerDetector(model=BrightRegionModel())
    img = _half_bright(1000, 750)
    result = det.predict(img)
    processed, _ = det.predict_processed(img)
    assert np.array_equal(result.heatmap, dl.to_original_size(processed, img.size))  # heatmap untouched
    assert result.max_score == float(result.heatmap.max())
    assert result.mean_score == float(result.heatmap.mean())
    assert result.area_pct == float(result.mask.mean() * 100)
    assert result.area_pct_090 == float((result.heatmap > 0.9).mean() * 100)
    assert result.top01pct_mean == regions.top_fraction_mean(result.heatmap)
    assert result.n_regions == 1 and result.regions[0].x0 == 0
    assert result.largest_region_pct == pytest.approx(result.area_pct)


def test_small_image_heatmap_returned_at_original_resolution():
    result = dl.DinolizerDetector(model=BrightRegionModel()).predict(_half_bright(300, 200))
    assert result.heatmap.shape == (200, 300)
    assert result.heatmap[:, :120].mean() > 0.9


@pytest.mark.parametrize("window_batch_size", [1, 3, 50])
def test_window_batch_size_does_not_change_result(window_batch_size):
    img = _half_bright(900, 700)
    ref = dl.DinolizerDetector(model=BrightRegionModel(), window_batch_size=4).predict(img)
    res = dl.DinolizerDetector(model=BrightRegionModel(), window_batch_size=window_batch_size).predict(img)
    assert np.allclose(ref.heatmap, res.heatmap, atol=1e-6)


def test_unavailable_when_weights_missing_regardless_of_gates(permissions, tmp_path):
    detector = dl.DinolizerDetector(models_dir=tmp_path)  # gates closed: loading is not gated
    assert not detector.available and "not downloaded" in detector.unavailable_reason


def test_load_failure_makes_model_unavailable_instead_of_crashing(monkeypatch, tmp_path):
    def broken_load(self, dtype):
        raise RuntimeError("Error(s) in loading state_dict\n\tdetails")

    monkeypatch.setattr(dl.DinolizerDetector, "_load", broken_load)
    detector = dl.DinolizerDetector(models_dir=tmp_path)
    assert not detector.available and detector.unavailable_reason.startswith("model failed to load")
