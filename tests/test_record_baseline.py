import numpy as np
import pytest

import record_dinolizer_baseline as rb
from stubs import dinolizer_stub, image


@pytest.fixture
def images_dir(tmp_path):
    folder = tmp_path / "images"
    folder.mkdir()
    image(600, 520, bright_left=True).save(folder / "a.png")
    image(520, 600, seed=1).save(folder / "b.png")
    return folder


def test_record_then_compare_is_bit_identical(images_dir, tmp_path):
    out = tmp_path / "baseline"
    paths = rb.image_paths(images_dir)
    manifest = rb.record(dinolizer_stub(), paths, out)
    assert set(manifest["images"]) == {"a.png", "b.png"}
    assert manifest["device"] == "cpu" and manifest["dtype"] == "fp32"
    assert rb.compare(dinolizer_stub(), paths, out) == {}


def test_compare_reports_a_changed_map(images_dir, tmp_path, monkeypatch):
    out = tmp_path / "baseline"
    paths = rb.image_paths(images_dir)
    rb.record(dinolizer_stub(), paths, out)
    original = rb.heatmaps
    monkeypatch.setattr(rb, "heatmaps", lambda d, p: ((n, h + np.float32(1e-7)) for n, h in original(d, p)))
    problems = rb.compare(dinolizer_stub(), paths, out)
    assert set(problems) == {"a.png", "b.png"} and "heatmap differs" in problems["a.png"]


def test_compare_reports_missing_and_tampered_files(images_dir, tmp_path):
    out = tmp_path / "baseline"
    paths = rb.image_paths(images_dir)
    rb.record(dinolizer_stub(), paths, out)
    stored = np.load(out / "a.png.npy")
    np.save(out / "a.png.npy", stored * 0)
    problems = rb.compare(dinolizer_stub(), paths[1:], out)
    assert problems == {"a.png": "baseline image not processed"}
    assert "does not match" in rb.compare(dinolizer_stub(), paths, out)["a.png"]


def test_refuses_target_inside_repository(images_dir):
    with pytest.raises(ValueError, match="outside the repository"):
        rb.record(dinolizer_stub(), rb.image_paths(images_dir), rb.REPO_ROOT / "baseline")
