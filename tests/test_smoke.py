import pytest

from forensics import runtime, smoke
from stubs import dinolizer_stub, image, probe_stub


def _images(n):
    return [(f"img{i}.png", image(seed=i)) for i in range(n)]


def test_difference_for_both_models():
    img = image(bright_left=True)
    p = probe_stub().predict(img)
    assert smoke.difference(p, p) == {"score_abs_diff": 0.0}
    d = dinolizer_stub().predict(img)
    assert smoke.difference(d, d) == {"heatmap_mean_abs_diff": 0.0, "mask_iou": 1.0}


def test_fp16_validation_needs_eight_images():
    with pytest.raises(ValueError, match="at least 8"):
        smoke.validate_fp16("probe", probe_stub(), _images(7))


@pytest.mark.parametrize("key,factory", [("probe", probe_stub), ("dinolizer", dinolizer_stub)])
def test_fp16_validation_report_enables_fp16(tmp_path, key, factory):
    detector = factory()
    report = smoke.validate_fp16(key, detector, _images(8))
    assert report["passed"], report
    assert report["n_images"] == 8 and len(report["per_image"]) == 8
    smoke.write_validation({key: report}, tmp_path)
    decision = runtime.resolve_dtype("fp16", key, detector.checksums, tmp_path, detector.device)
    assert decision.name == "fp16"


def test_fp16_validation_failure_is_recorded(monkeypatch):
    monkeypatch.setattr(smoke, "PROBE_FP16_TOL", -1.0)
    report = smoke.validate_fp16("probe", probe_stub(), _images(8))
    assert report["passed"] is False


def test_benchmark_rows_include_memory_and_device():
    detector = probe_stub()
    results = smoke.run(detector, _images(2))
    rows = smoke.benchmark_rows("probe", type("L", (), {"load_s": 1.234})(), results)
    assert len(rows) == 2
    assert {"device", "dtype", "time_s", "peak_mem_mb", "mem_source", "load_s"} <= set(rows[0])


def test_main_reports_unavailable_models(tmp_path, permissions, capsys, monkeypatch):
    from forensics.registry import Loaded

    class Unavailable:
        available = False
        unavailable_reason = "weights not downloaded (stub)"

    monkeypatch.setattr(smoke, "build", lambda key, settings: Loaded(Unavailable()))
    image().save(tmp_path / "a.png")
    assert smoke.main(["--images", str(tmp_path), "--device", "cpu"]) == 1
    out = capsys.readouterr().out
    assert "probe on cpu: unavailable" in out and "dinolizer on cpu: unavailable" in out


def test_main_without_images(tmp_path):
    assert smoke.main(["--images", str(tmp_path)]) == 1
