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


# --- exact peak-preserving downscale (R3) ---------------------------------

def _bin_of(p, n_in, n_out):
    return int(np.searchsorted(overlay.bin_starts(n_in, n_out), p, side="right") - 1)


@pytest.mark.parametrize("scale", [2.0, 2.5, 3.7, 1.03])
@pytest.mark.parametrize("where", ["top-left", "top-right", "bottom-left", "bottom-right",
                                   "top-edge", "bottom-edge", "left-edge", "right-edge", "inside"])
def test_single_pixel_kept_exactly_in_its_bin(scale, where):
    h_in, w_in = 437, 611
    h_out, w_out = round(h_in / scale), round(w_in / scale)
    y = {"top": 0, "bottom": h_in - 1}.get(where.split("-")[0], h_in // 3)
    x = {"left": 0, "right": w_in - 1}.get(where.split("-")[-1], w_in // 3)
    if where == "left-edge":
        y, x = h_in // 2, 0
    elif where == "right-edge":
        y, x = h_in // 2, w_in - 1
    heat = np.zeros((h_in, w_in), dtype=np.float32)
    heat[y, x] = 0.99
    out = overlay.downscale_max(heat, (w_out, h_out))
    assert out.shape == (h_out, w_out)
    assert out.max() == np.float32(0.99)
    assert out[_bin_of(y, h_in, h_out), _bin_of(x, w_in, w_out)] == np.float32(0.99)
    assert np.count_nonzero(out) == 1


def test_bins_cover_every_pixel_once():
    for n_in, n_out in [(4000, 1600), (3000, 1200), (1001, 1000), (7, 3), (5, 5)]:
        starts = overlay.bin_starts(n_in, n_out)
        sizes = np.diff(np.append(starts, n_in))
        assert starts[0] == 0 and (sizes >= 1).all() and sizes.sum() == n_in


def test_max_is_preserved_for_random_arrays():
    rng = np.random.default_rng(0)
    for _ in range(25):
        h, w = rng.integers(20, 400, 2)
        a = rng.random((h, w), dtype=np.float32)
        size = (int(rng.integers(1, w + 1)), int(rng.integers(1, h + 1)))
        assert overlay.downscale_max(a, size).max() == a.max()


def test_one_pixel_line_survives_display_downscale():
    heat = np.zeros((3000, 4000), dtype=np.float32)
    heat[1501, 1000:3000] = 0.9
    mask = (heat > 0.5).astype(np.uint8)
    size = overlay.display_size((4000, 3000))
    small_heat = overlay.downscale_max(heat, size)
    small_mask = overlay.downscale_max(mask, size)
    assert small_heat.max() == np.float32(0.9)
    assert small_mask.sum(axis=1).max() >= (3000 - 1000) * size[0] // 4000 - 1  # still a full line


def test_array_already_at_display_size_is_unchanged():
    a = np.random.default_rng(1).random((300, 400), dtype=np.float32)
    assert overlay.downscale_max(a, (400, 300)) is a


def test_upscaling_is_refused():
    with pytest.raises(ValueError):
        overlay.downscale_max(np.zeros((10, 10)), (20, 10))


# --- rendering (R1, R2) -----------------------------------------------------

@pytest.mark.parametrize("opacity", [0.0, 0.3, 1.0])
def test_zero_heatmap_leaves_photo_unchanged(opacity):
    img = Image.fromarray(np.random.default_rng(2).integers(0, 256, (300, 400, 3), dtype=np.uint8))
    heat = np.zeros((300, 400), dtype=np.float32)
    out = overlay.overlay(img, heat, heat.astype(np.uint8), "heatmap", opacity)
    assert np.array_equal(np.asarray(out), np.asarray(img))


def test_heatmap_opacity_follows_probability():
    img = Image.new("RGB", (100, 10), (0, 0, 0))
    heat = np.tile(np.linspace(0, 1, 100, dtype=np.float32), (10, 1))
    out = np.asarray(overlay.overlay(img, heat, heat.astype(np.uint8), "heatmap", 1.0)).astype(int)
    colours = overlay.colorize(heat).astype(int)
    assert np.allclose(out[5], np.rint(colours[5] * heat[5][:, None]), atol=1)


def test_mask_outline_is_fully_coloured_at_low_opacity():
    img = Image.new("RGB", (4000, 3000), (10, 20, 30))
    mask = np.zeros((3000, 4000), dtype=np.uint8)
    mask[1500:1506, 2000:2300] = 1
    out = np.asarray(overlay.overlay(img, mask.astype(np.float32), mask, "mask", 0.1))
    red = np.all(out == overlay.MASK_RGB, axis=-1)
    assert red.any()
    ys, xs = np.nonzero(red)
    assert 600 - 3 <= ys.min() and ys.max() <= 603 + 3 and 800 - 3 <= xs.min() and xs.max() <= 920 + 3


def test_mask_outline_hidden_at_zero_opacity():
    img, heat, mask = _inputs()
    out = np.asarray(overlay.overlay(img, heat, mask, "mask", 0.0))
    assert np.array_equal(out, np.asarray(img))
