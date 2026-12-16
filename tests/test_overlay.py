import numpy as np
import pytest
from PIL import Image

from forensics import overlay


def _inputs():
    img = Image.new("RGB", (400, 300), (10, 20, 30))
    heat = np.zeros((300, 400), dtype=np.float32)
    heat[:, :200] = 1.0
    return img, heat, (heat > 0.5).astype(np.uint8)


def test_zero_opacity_returns_original():
    img, heat, mask = _inputs()
    out = np.asarray(overlay.overlay(img, heat, mask, "heatmap", 0.0))
    assert np.array_equal(out, np.asarray(img))


def test_mask_overlay_only_tints_masked_pixels():
    img, heat, mask = _inputs()
    out = np.asarray(overlay.overlay(img, heat, mask, "mask", 1.0))
    assert tuple(out[150, 100]) == (255, 0, 0)
    assert tuple(out[150, 300]) == (10, 20, 30)


def test_large_images_are_downscaled_for_display():
    img = Image.new("RGB", (4000, 3000))
    heat = np.zeros((3000, 4000), dtype=np.float32)
    out = overlay.overlay(img, heat, heat.astype(np.uint8), "heatmap", 0.5)
    assert max(out.size) == overlay.DISPLAY_MAX_SIDE


def test_invalid_arguments():
    img, heat, mask = _inputs()
    with pytest.raises(ValueError):
        overlay.overlay(img, heat, mask, "heatmap", 1.5)
    with pytest.raises(ValueError):
        overlay.overlay(img, heat, mask, "contour", 0.5)
