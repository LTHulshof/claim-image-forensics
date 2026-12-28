"""Weight-gated: the benchmark's PROBE mean score is the detector's upstream score, bit for bit."""
import csv
import shutil

import pytest

import record_probe_baseline as rb
from evaluation import benchmark as bm

pytestmark = pytest.mark.weights


def test_benchmark_mean_score_equals_the_detector_score(weights_ready, tmp_path):
    from forensics.probe import ProbeDetector

    paths = list(rb.image_paths(rb.DEFAULT_IMAGES))[:2]
    if not paths:
        pytest.skip(f"no images in {rb.DEFAULT_IMAGES}")
    folder = tmp_path / "images" / "core"
    folder.mkdir(parents=True)
    rows = []
    for i, path in enumerate(paths):
        target = folder / f"p-{i:06d}{path.suffix.lower()}"
        shutil.copyfile(path, target)
        rows.append({"benchmark": "core", "file": target.relative_to(tmp_path).as_posix(), "label": "real",
                     "label_raw": "real", "generator": "camera", "source_parquet": "datasets/core/p.parquet",
                     "row": i})
    with (tmp_path / "labels.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    detector = ProbeDetector(device="cpu", dtype="fp32")
    assert detector.available, detector.unavailable_reason
    params = {"root": str(tmp_path), "benchmarks": ["core"], "models": ["probe"], "limit": None, "seed": 0,
              "threshold": 0.5, "device": "cpu", "dtype": "fp32", "image_batch_size": 1,
              "probe_patch_batch_size": 8, "dinolizer_window_batch_size": 4}
    bm.evaluate(bm.read_labels(tmp_path), params, lambda k: detector, tmp_path / "out", log=lambda *_: None)
    with (tmp_path / "out" / "predictions.csv").open(newline="") as fh:
        predictions = list(csv.DictReader(fh))
    for row in predictions:
        image, _ = bm.load_benchmark_image(tmp_path / row["file"])
        result = detector.predict(image)
        assert float(row["score_mean"]) == float(row["score"]) == result.score, row["file"]
        assert float(row["score_max_all"]) == result.max_local_score
        assert float(row["score_max_regular"]) == result.max_regular_score
        assert float(row["score_weighted"]) == result.weighted_score
        assert float(row["score_avg_prob_weighted"]) == result.average_tile_probability
