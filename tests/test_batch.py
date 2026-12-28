import csv
import io

import cv2
import numpy as np
import pytest
from PIL import Image

import stubs
from forensics import batch, overlay
from forensics.images import load_image


def _png(seed=0, **kw):
    buf = io.BytesIO()
    stubs.image(seed=seed, **kw).save(buf, format="PNG")
    return buf.getvalue()


def _detectors():
    return {"probe": stubs.probe_stub(), "dinolizer": stubs.dinolizer_stub()}


def test_ten_images_batch_four_gives_ten_rows_in_order():
    files = [(f"img{i}.png", _png(i)) for i in range(10)]
    progress = []
    items = batch.process(files, _detectors(), 4, on_progress=lambda d, t: progress.append((d, t)))
    assert [i.filename for i in items] == [f"img{i}.png" for i in range(10)]
    assert progress[-1] == (10, 10) and len(progress) == 10
    assert all(i.probe and i.dinolizer and not i.errors for i in items)


def test_chunking_follows_image_batch_size():
    seen = []

    class Recorder:
        def predict(self, image):
            seen.append(image.size)
            return stubs.probe_stub().predict(image)

    files = [(f"{i}.png", _png(i)) for i in range(5)]
    chunk_sizes = [len(c) for c in batch.chunks(files, 2)]
    assert chunk_sizes == [2, 2, 1]
    batch.process(files, {"probe": Recorder()}, 2)
    assert len(seen) == 5


def test_corrupt_file_becomes_error_row_and_batch_continues():
    files = [("ok1.png", _png(1)), ("bad.png", b"garbage"), ("ok2.png", _png(2))]
    items = batch.process(files, _detectors(), 4)
    rows = [batch.row(i) for i in items]
    assert rows[1]["error"].startswith("cannot decode")
    assert rows[1]["probe_score"] == "" and rows[0]["probe_score"] != "" and rows[2]["probe_score"] != ""


def test_model_exception_is_captured_per_image():
    class Exploding:
        def predict(self, image):
            raise RuntimeError("MPS op not supported")

    items = batch.process([("a.png", _png())], {"probe": Exploding(), "dinolizer": stubs.dinolizer_stub()}, 4)
    assert "probe: RuntimeError: MPS op not supported" in items[0].errors[0]
    assert items[0].dinolizer is not None


def test_csv_has_exact_columns_and_values():
    items = batch.process([("a.png", _png(bright_left=True))], _detectors(), 4)
    data = batch.to_csv([batch.row(i) for i in items]).decode()
    reader = csv.DictReader(io.StringIO(data))
    assert reader.fieldnames == batch.CSV_COLUMNS
    assert reader.fieldnames[:12] == ["filename", "width", "height", "probe_score", "probe_label", "probe_time_s",
                                      "dinolizer_max", "dinolizer_mean", "dinolizer_area_pct", "dinolizer_time_s",
                                      "device", "error"]
    (r,) = list(reader)
    assert r["filename"] == "a.png" and r["width"] == "600" and r["device"] == "cpu" and r["dtype"] == "fp32"
    assert 0 <= float(r["probe_score"]) <= 1 and float(r["dinolizer_area_pct"]) == pytest.approx(50, abs=5)


def test_extra_columns_are_appended():
    item = batch.BatchItem("x.png", extra={"category": "edited"})
    data = batch.to_csv([batch.row(item)]).decode()
    assert data.splitlines()[0].endswith(",category")


def test_full_resolution_arrays_dropped_after_shrink():
    (item,) = batch.process([("big.png", _png())], _detectors(), 4)
    assert item.preview is not None and item.preview_heatmap is not None
    assert item.dinolizer.heatmap.size == 0


def test_invalid_batch_size():
    with pytest.raises(ValueError):
        batch.process([], {}, 0)


# --- full-resolution previews, crops and region columns (dinolizer-display) --

class FixedHeatmap:
    """Detector stub returning a given full-resolution heatmap via the real result builder."""
    key, name, available = "dinolizer", "DinoLizer", True

    def __init__(self, heatmap):
        self.heatmap = heatmap

    def predict(self, image):
        from forensics.dinolizer import result_from_heatmap
        from forensics.results import RunInfo

        return result_from_heatmap(self.heatmap.copy(), 1, RunInfo(0.1, "cpu", "fp32", 1.0, "test"))


def _thin_and_sharp():
    heat = np.full((3000, 4000), 0.02, dtype=np.float32)
    for i in range(7):  # larger, weaker regions
        heat[100 + i * 400: 300 + i * 400, 200:800] = 0.6
    heat[1501, 2000:2600] = 0.97     # 1-px-high scratch
    heat[2500:2503, 3500:3503] = 0.99  # tiny, sharpest
    return heat


def _png_size(w, h):
    buf = io.BytesIO()
    Image.new("RGB", (w, h), (80, 80, 80)).save(buf, format="PNG")
    return buf.getvalue()


def test_thin_region_survives_in_preview_mask_from_full_resolution():
    heat = _thin_and_sharp()
    (item,) = batch.process([("big.png", _png_size(4000, 3000))], {"dinolizer": FixedHeatmap(heat)}, 1)
    h, w = item.preview_mask.shape
    assert (w, h) == overlay.display_size((4000, 3000))
    row = 1501 * h // 3000
    assert item.preview_mask[row - 1: row + 2, 2000 * w // 4000: 2600 * w // 4000].any(axis=0).all()
    old_style = cv2.resize(heat, (w, h), interpolation=cv2.INTER_LINEAR) > 0.5  # what the old preview did
    assert item.preview_mask.sum() > old_style.sum()
    assert float(item.preview_heatmap.max()) == pytest.approx(0.99, abs=1e-3)


def test_crops_for_both_orders_kept_after_arrays_released():
    from forensics import regions

    (item,) = batch.process([("big.png", _png_size(4000, 3000))], {"dinolizer": FixedHeatmap(_thin_and_sharp())}, 1)
    d = item.dinolizer
    assert d.heatmap.size == 0 and d.mask.size == 0 and d.n_regions == 9
    for by in regions.SORT_KEYS:
        selection = regions.crop_selection(d.regions, by)
        assert all(r in item.preview_crops for r in selection)
    sharp = max(d.regions, key=lambda r: r.peak)
    assert sharp in regions.crop_selection(d.regions, "area")
    assert item.preview_crops[sharp].render("heatmap", 0.5).size[0] > 0


def test_metrics_and_row_identical_before_and_after_preview():
    image = Image.open(io.BytesIO(_png_size(4000, 3000))).convert("RGB")
    item = batch.BatchItem("big.png", 4000, 3000, dinolizer=FixedHeatmap(_thin_and_sharp()).predict(image))
    before = batch.row(item)
    metrics = {k: getattr(item.dinolizer, k) for k in
               ("max_score", "mean_score", "area_pct", "area_pct_090", "top01pct_mean", "regions")}
    item.shrink(image)
    assert batch.row(item) == before
    assert {k: getattr(item.dinolizer, k) for k in metrics} == metrics


def test_single_batch_and_csv_values_agree():
    data = _png(bright_left=True)
    single = stubs.dinolizer_stub().predict(load_image(data))
    (item,) = batch.process([("a.png", data)], {"dinolizer": stubs.dinolizer_stub()}, 1)
    (r,) = list(csv.DictReader(io.StringIO(batch.to_csv([batch.row(item)]).decode())))
    expected = {
        "dinolizer_max": round(single.max_score, 4), "dinolizer_mean": round(single.mean_score, 4),
        "dinolizer_area_pct": round(single.area_pct, 2), "dinolizer_regions": single.n_regions,
        "dinolizer_largest_region_pct": round(single.largest_region_pct, 6),
        "dinolizer_area_pct_090": round(single.area_pct_090, 6),
        "dinolizer_top01pct_mean": round(single.top01pct_mean, 4),
    }
    for column, value in expected.items():
        assert float(r[column]) == pytest.approx(value, abs=1e-12), column
    assert item.dinolizer.regions == single.regions and item.dinolizer.max_score == single.max_score


def test_csv_appends_region_columns_after_existing_ones():
    assert batch.CSV_COLUMNS[-16:-9] == ["probe_peak_mem_mb", "dinolizer_peak_mem_mb", "dtype",
                                      "dinolizer_regions", "dinolizer_largest_region_pct",
                                      "dinolizer_area_pct_090", "dinolizer_top01pct_mean"]


# --- PROBE tile columns (probe-tiles) ----------------------------------------

def test_csv_appends_probe_tile_columns_last():
    assert batch.CSV_COLUMNS[-9:-2] == ["probe_max_tile_score", "probe_tiles", "probe_tiles_over_05",
                                      "probe_unanalysed_pct",
                                      "probe_edge_tiles", "probe_tiles_over_05_edge", "probe_coverage_pct"]
    assert batch.CSV_COLUMNS[:12] == ["filename", "width", "height", "probe_score", "probe_label", "probe_time_s",
                                      "dinolizer_max", "dinolizer_mean", "dinolizer_area_pct", "dinolizer_time_s",
                                      "device", "error"]


def test_probe_tile_metrics_agree_between_single_batch_and_csv():
    data = _png_size(1008, 700)
    single = stubs.probe_stub().predict(load_image(data))
    (item,) = batch.process([("a.png", data)], {"probe": stubs.probe_stub()}, 1)
    assert item.probe.tile_logits == single.tile_logits            # kept after shrink
    (r,) = list(csv.DictReader(io.StringIO(batch.to_csv([batch.row(item)]).decode())))
    assert float(r["probe_max_tile_score"]) == pytest.approx(round(single.max_tile_score, 4), abs=1e-12)
    assert int(r["probe_tiles"]) == 6 and int(r["probe_tiles_over_05"]) == single.tiles_over_05_regular
    assert int(r["probe_edge_tiles"]) == 3 and int(r["probe_tiles_over_05_edge"]) == single.tiles_over_05_edge
    assert single.max_tile_score == single.max_local_score                # covers the edge tiles
    assert float(r["probe_coverage_pct"]) == 100.0
    assert float(r["probe_unanalysed_pct"]) == pytest.approx(round(single.unanalysed_pct, 4), abs=1e-12)
    assert float(r["probe_unanalysed_pct"]) == pytest.approx(4.0)


# --- PROBE pixel-weighted columns (probe-weighted-scores) ----------------------

def test_csv_appends_the_pixel_weighted_columns_last():
    assert batch.CSV_COLUMNS[-2:] == ["probe_weighted_score", "probe_avg_tile_probability"]


def test_pixel_weighted_columns_match_the_result():
    data = _png_size(1008, 700)
    single = stubs.probe_stub().predict(load_image(data))
    (item,) = batch.process([("a.png", data)], {"probe": stubs.probe_stub()}, 1)
    (r,) = list(csv.DictReader(io.StringIO(batch.to_csv([batch.row(item)]).decode())))
    assert float(r["probe_weighted_score"]) == pytest.approx(round(single.weighted_score, 4), abs=1e-12)
    assert float(r["probe_avg_tile_probability"]) == pytest.approx(round(single.average_tile_probability, 4),
                                                                   abs=1e-12)
