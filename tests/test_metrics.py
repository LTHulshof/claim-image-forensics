import numpy as np
import pandas as pd
import pytest
from PIL import Image

from evaluation import metrics


def test_auc_single_class_is_none_not_crash():
    assert metrics.auc([1, 1, 1], [0.2, 0.5, 0.9]) is None
    assert metrics.auc([], []) is None


def test_auc_and_accuracy_basic_and_nan_scores_skipped():
    assert metrics.auc([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]) == pytest.approx(0.75)
    assert metrics.auc([0, 1, 1], [0.1, 0.9, np.nan]) == 1.0
    assert metrics.accuracy([0, 1], [0.2, 0.7]) == 1.0
    assert metrics.accuracy([0, 1], [np.nan, np.nan]) is None


def test_localisation_matches_upstream_formulas():
    gt = np.zeros((10, 10), dtype=np.uint8)
    gt[:, :5] = 1
    pred = np.zeros_like(gt)
    pred[:, :4] = 1
    out = metrics.localisation(pred, gt)
    tp, fp, fn = 40, 0, 10
    assert out["loc_iou"] == pytest.approx(tp / (tp + fp + fn))
    precision, recall = tp / (tp + fp), tp / (tp + fn)
    assert out["loc_f1"] == pytest.approx(2 * precision * recall / (precision + recall))
    assert out["gt_area_pct"] == pytest.approx(50.0)


def test_empty_masks_iou_one_f1_zero_like_upstream():
    empty = np.zeros((4, 4), dtype=np.uint8)
    assert metrics.localisation(empty, empty) == {"loc_f1": 0.0, "loc_iou": 1.0, "gt_area_pct": 0.0}


def test_all_positive_mask():
    full = np.ones((4, 4), dtype=np.uint8)
    assert metrics.localisation(full, full)["loc_iou"] == 1.0
    assert metrics.localisation(np.zeros_like(full), full) == {"loc_f1": 0.0, "loc_iou": 0.0, "gt_area_pct": 100.0}


def test_shape_mismatch_raises():
    with pytest.raises(ValueError):
        metrics.localisation(np.zeros((2, 2)), np.zeros((3, 3)))


def test_load_mask_resizes_nearest_and_binarises(tmp_path):
    arr = np.zeros((50, 100), dtype=np.uint8)
    arr[:, :50] = 1  # any value > 0 counts, as upstream
    Image.fromarray(arr).save(tmp_path / "m.png")
    mask = metrics.load_mask(tmp_path / "m.png", (200, 100))
    assert mask.shape == (100, 200) and set(np.unique(mask)) == {0, 1}
    assert mask[:, :100].all() and not mask[:, 100:].any()


@pytest.mark.parametrize("pct,expected", [(0.0, "<1%"), (0.99, "<1%"), (1.0, "1-5%"), (5.0, "5-20%"),
                                          (19.9, "5-20%"), (20.0, ">20%"), (100.0, ">20%"),
                                          (float("nan"), "no mask"), (None, "no mask")])
def test_area_bins(pct, expected):
    assert metrics.area_bin(pct) == expected


def test_summarise_tables():
    df = pd.DataFrame([
        {"category": "original", "manipulation_type": "original", "probe_score": 0.1, "dinolizer_max": 0.2},
        {"category": "benign", "manipulation_type": "jpeg", "probe_score": 0.3, "dinolizer_max": 0.1},
        {"category": "synthetic", "manipulation_type": "synthetic", "probe_score": 0.9, "dinolizer_max": 0.4},
        {"category": "edited", "manipulation_type": "dent", "probe_score": 0.6, "dinolizer_max": 0.9,
         "loc_f1": 0.7, "loc_iou": 0.6, "gt_area_pct": 3.0},
        {"category": "edited", "manipulation_type": "dent", "probe_score": "", "dinolizer_max": 0.8,
         "loc_f1": 0.5, "loc_iou": 0.4, "gt_area_pct": 30.0},
    ])
    tables = metrics.summarise(df)
    comp = tables["comparisons"]
    overall = comp[(comp["comparison"].str.startswith("AI")) & (comp["model"] == "PROBE")].iloc[0]
    assert overall["auc"] == 1.0 and overall["n_positive"] == 3
    by_cat = tables["by_category"].set_index("category")
    assert pd.isna(by_cat.loc["original", "PROBE AUC vs genuine"])
    assert by_cat.loc["edited", "loc IoU mean"] == pytest.approx(0.5)
    assert set(tables["by_area"]["area_bin"]) == {"1-5%", ">20%"}
    assert "dent" in set(tables["by_manipulation_type"]["manipulation_type"])
