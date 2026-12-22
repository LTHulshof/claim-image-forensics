import pytest

import record_probe_baseline as rb
from stubs import image, probe_stub


@pytest.fixture
def images_dir(tmp_path):
    root = tmp_path / "images"
    (root / "real").mkdir(parents=True)
    (root / "fake").mkdir()
    image(700, 400, seed=1).save(root / "real" / "a.jpg")
    image(400, 400, seed=2).save(root / "fake" / "b.png")
    return root


def test_record_then_compare_is_bit_identical(images_dir, tmp_path):
    out = tmp_path / "baseline" / "scores.json"
    baseline = rb.record(probe_stub(), images_dir, out)
    assert set(baseline["images"]) == {"real/a.jpg", "fake/b.png"}
    assert rb.compare(probe_stub(), images_dir, out) == {}


def test_compare_reports_a_changed_score(images_dir, tmp_path, monkeypatch):
    out = tmp_path / "scores.json"
    rb.record(probe_stub(), images_dir, out)
    original = rb.scores
    monkeypatch.setattr(rb, "scores", lambda d, p, r: {k: {**v, "score": v["score"] + "1"}
                                                       for k, v in original(d, p, r).items()})
    problems = rb.compare(probe_stub(), images_dir, out)
    assert set(problems) == {"real/a.jpg", "fake/b.png"} and problems["real/a.jpg"].startswith("changed")


def test_compare_reports_missing_images(images_dir, tmp_path):
    out = tmp_path / "scores.json"
    rb.record(probe_stub(), images_dir, out)
    (images_dir / "fake" / "b.png").unlink()
    assert rb.compare(probe_stub(), images_dir, out) == {"fake/b.png": "baseline image not processed"}


def test_refuses_target_inside_repository(images_dir):
    with pytest.raises(ValueError, match="outside the repository"):
        rb.record(probe_stub(), images_dir, rb.REPO_ROOT / "scores.json")
