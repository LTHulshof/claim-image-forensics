import csv
import io

import pytest

import stubs
from forensics import batch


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
