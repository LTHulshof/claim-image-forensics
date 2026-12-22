import math

import numpy as np
import pytest
from PIL import Image

from forensics import regions as rg
from forensics.results import Region


def _result_arrays(heat):
    heat = heat.astype(np.float32)
    return heat, (heat > 0.5).astype(np.uint8)


def test_single_pixel_of_099_is_max_one_region_and_first_crop():
    heat = np.full((800, 1200), 0.01, dtype=np.float32)
    heat[400, 700] = 0.99
    heat, mask = _result_arrays(heat)
    metrics = rg.detection_metrics(heat, mask)
    found = rg.find_regions(mask, heat)
    assert metrics["max_score"] == pytest.approx(0.99)
    assert found == [Region(700, 400, 701, 401, 1, 1 / heat.size * 100, pytest.approx(0.99))]
    assert rg.crop_selection(found, "peak")[0] == found[0]
    assert rg.crop_selection(found, "area")[0] == found[0]


def test_small_high_confidence_region_in_low_probability_surroundings():
    heat = np.full((600, 900), 0.05, dtype=np.float32)
    heat[300:304, 100:140] = 0.98
    heat, mask = _result_arrays(heat)
    (region,) = rg.find_regions(mask, heat)
    assert (region.x0, region.y0, region.x1, region.y1) == (100, 300, 140, 304)
    assert region.area_px == 160 and region.area_pct == pytest.approx(160 / heat.size * 100)
    assert region.peak == pytest.approx(0.98)


@pytest.fixture
def one_small_sharp_seven_large_weak():
    heat = np.zeros((1000, 1600), dtype=np.float32)
    for i in range(7):  # 7 larger regions with peak 0.6
        heat[50 + i * 130: 150 + i * 130, 100:400] = 0.6
    heat[500:505, 1200:1205] = 0.98  # small, sharp
    return _result_arrays(heat)


def test_small_sharp_region_first_by_peak_and_kept_by_area(one_small_sharp_seven_large_weak):
    heat, mask = one_small_sharp_seven_large_weak
    found = rg.find_regions(mask, heat)
    assert len(found) == 8
    sharp = max(found, key=lambda r: r.peak)
    assert rg.order_regions(found, "peak")[0] == sharp
    assert rg.order_regions(found, "area")[-1] == sharp  # smallest when sorted by area
    by_area = rg.crop_selection(found, "area")
    assert len(by_area) == rg.N_CROPS and sharp in by_area
    assert rg.crop_selection(found, "peak")[0] == sharp


def test_all_regions_kept_with_exact_values():
    heat = np.zeros((100, 200), dtype=np.float32)
    heat[10:20, 10:30] = 0.7      # 200 px
    heat[50:51, 100:101] = 0.95   # 1 px
    heat[60:90, 150:190] = 0.55   # 1200 px
    heat[70, 160] = 0.8
    heat, mask = _result_arrays(heat)
    found = rg.find_regions(mask, heat)
    assert {(r.x0, r.y0, r.x1, r.y1, r.area_px, round(r.peak, 4)) for r in found} == {
        (10, 10, 30, 20, 200, 0.7), (100, 50, 101, 51, 1, 0.95), (150, 60, 190, 90, 1200, 0.8)}
    assert [r.area_px for r in rg.order_regions(found, "area")] == [1200, 200, 1]
    assert [round(r.peak, 2) for r in rg.order_regions(found, "peak")] == [0.95, 0.8, 0.7]


def test_eight_connectivity_joins_diagonal_neighbours():
    mask = np.zeros((10, 10), dtype=np.uint8)
    mask[2, 2] = mask[3, 3] = 1
    assert len(rg.find_regions(mask, mask.astype(np.float32))) == 1


def test_empty_mask_has_no_regions():
    heat = np.full((50, 50), 0.4, dtype=np.float32)
    assert rg.find_regions((heat > 0.5).astype(np.uint8), heat) == []
    assert rg.crop_selection([], "peak") == []


def test_metrics_match_hand_computed_values():
    heat = np.zeros((100, 100), dtype=np.float32)  # 10 000 px -> top 0.1% = 10 px
    heat[0, :5] = 0.95
    heat[0, 5:8] = 0.92
    heat[0, 8:20] = 0.6
    heat[1, :2] = 0.4
    heat, mask = _result_arrays(heat)
    m = rg.detection_metrics(heat, mask)
    assert m["area_pct"] == pytest.approx(20 / 100)
    assert m["area_pct_090"] == pytest.approx(8 / 100)
    assert m["top01pct_mean"] == pytest.approx((5 * 0.95 + 3 * 0.92 + 2 * 0.6) / 10, abs=1e-6)


def test_top_fraction_uses_at_least_one_pixel():
    heat = np.zeros((10, 10), dtype=np.float32)
    heat[3, 3] = 0.7
    assert rg.top_fraction_mean(heat) == pytest.approx(0.7)
    big = np.zeros((1001, 1000), dtype=np.float32)
    k = math.ceil(0.001 * big.size)
    big.ravel()[:k] = 1.0
    assert rg.top_fraction_mean(big) == pytest.approx(1.0)


def test_crop_box_padding_minimum_and_clipping():
    size = (1000, 800)
    big = Region(100, 100, 500, 300, 0, 0.0, 0.9)
    assert rg.crop_box(big, size) == (0, 50, 600, 350)
    tiny = Region(500, 400, 501, 401, 1, 0.0, 0.9)
    x0, y0, x1, y1 = rg.crop_box(tiny, size)
    assert (x1 - x0, y1 - y0) == (128, 128) and x0 <= 500 < x1 and y0 <= 400 < y1
    corner = Region(995, 795, 1000, 800, 25, 0.0, 0.9)
    assert rg.crop_box(corner, size) == (1000 - 128, 800 - 128, 1000, 800)
    small_image = Region(0, 0, 50, 40, 0, 0.0, 0.9)
    assert rg.crop_box(small_image, (90, 60)) == (0, 0, 90, 60)


def test_crops_keep_small_region_visible_and_cover_both_orders(one_small_sharp_seven_large_weak):
    heat, mask = one_small_sharp_seven_large_weak
    image = Image.new("RGB", (heat.shape[1], heat.shape[0]), (90, 90, 90))
    found = rg.find_regions(mask, heat)
    crops = rg.crops_for_both_orders(image, heat, mask, found)
    assert set(rg.crop_selection(found, "peak")) | set(rg.crop_selection(found, "area")) == set(crops)
    sharp = max(found, key=lambda r: r.peak)
    crop = crops[sharp]
    assert crop.heatmap.max() == np.float32(0.98) and crop.mask.max() == 1
    rendered = np.asarray(crop.render("mask", 0.1))
    assert np.all(rendered == (255, 0, 0), axis=-1).any()
    assert crop.caption == f"peak 0.980 · {sharp.area_pct:.3g}% of image"


def test_at_most_six_crops_per_order():
    heat = np.zeros((100, 400), dtype=np.float32)
    for i in range(8):
        heat[10:20, i * 40: i * 40 + 5 + i] = 0.6 + i * 0.01
    heat, mask = _result_arrays(heat)
    found = rg.find_regions(mask, heat)
    assert len(found) == 8
    assert len(rg.crop_selection(found, "peak")) == 6 and len(rg.crop_selection(found, "area")) == 6
    assert [row["rank"] for row in rg.region_table(found)] == list(range(1, 9))


def test_unknown_sort_key():
    with pytest.raises(ValueError):
        rg.order_regions([], "size")
