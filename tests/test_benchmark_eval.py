import csv
import subprocess

import numpy as np
import pytest
from PIL import Image

from conftest import REPO
from evaluation import benchmark as bm


def make_benchmark(root, sizes=None, formats=("jpg",)):
    """A tiny benchmark folder: images/<b>/... and labels.csv, like download_datasets.py writes."""
    sizes = sizes or {"core": (3, 5), "reddit": (2, 2), "cf": (4, 2)}   # (real, ai)
    rows, k = [], 0
    for bench, (n_real, n_ai) in sizes.items():
        folder = root / "images" / bench
        folder.mkdir(parents=True, exist_ok=True)
        for i, label in enumerate(["real"] * n_real + ["ai"] * n_ai):
            fmt = formats[k % len(formats)]
            k += 1
            path = folder / f"p-{i:06d}.{fmt}"
            colour = (200, 30, 30) if label == "ai" else (30, 30, 200)
            Image.new("RGB", (40, 30), colour).save(path, format={"jpg": "JPEG", "tif": "TIFF"}.get(fmt, fmt.upper()))
            rows.append({"benchmark": bench, "file": path.relative_to(root).as_posix(), "label": label,
                         "label_raw": label, "generator": f"gen{i % 2}" if label == "ai" else "camera",
                         "source_parquet": f"datasets/{bench}/p.parquet", "row": i})
    with (root / "labels.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return root


def test_default_selects_all_benchmarks_in_order(tmp_path):
    items = bm.read_labels(make_benchmark(tmp_path))
    chosen = bm.select(items)
    assert [i.benchmark for i in chosen] == ["core"] * 8 + ["reddit"] * 4 + ["cf"] * 6
    assert sum(i.label for i in chosen) == 9


def test_subset_selects_only_those_benchmarks(tmp_path):
    items = bm.read_labels(make_benchmark(tmp_path))
    assert {i.benchmark for i in bm.select(items, ["reddit", "cf"])} == {"reddit", "cf"}


def test_limit_is_reproducible_and_keeps_the_label_ratio(tmp_path):
    sizes = {"core": (300, 700), "reddit": (50, 150), "cf": (100, 200)}
    items = bm.read_labels(make_benchmark(tmp_path, sizes))
    a, b = bm.select(items, limit=100, seed=0), bm.select(items, limit=100, seed=0)
    assert a == b and bm.select(items, limit=100, seed=1) != a
    for bench, (real, ai) in sizes.items():
        part = [i for i in a if i.benchmark == bench]
        assert len(part) == 100
        assert abs(sum(i.label for i in part) - 100 * ai / (real + ai)) <= 1


def test_limit_larger_than_a_benchmark_takes_all_of_it(tmp_path):
    items = bm.read_labels(make_benchmark(tmp_path))
    assert len(bm.select(items, ["reddit"], limit=50)) == 4


def test_paths_outside_images_are_refused(tmp_path):
    make_benchmark(tmp_path)
    text = (tmp_path / "labels.csv").read_text().replace("images/core/p-000000.jpg", "../secret.jpg")
    (tmp_path / "labels.csv").write_text(text)
    with pytest.raises(bm.BenchmarkError, match="outside images/"):
        bm.read_labels(tmp_path)


def test_missing_labels_csv_explains_what_to_run(tmp_path):
    with pytest.raises(bm.BenchmarkError, match="download_datasets.py"):
        bm.read_labels(tmp_path)


def test_results_folder_is_gitignored():
    assert subprocess.run(["git", "check-ignore", "-q", "results/benchmark-x/results.json"], cwd=REPO).returncode == 0
