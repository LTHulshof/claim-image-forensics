import csv
import json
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


# --- decoding, runner, resume ------------------------------------------------

import io  # noqa: E402

import pandas as pd  # noqa: E402

from forensics import images  # noqa: E402
from stubs import dinolizer_stub, probe_stub  # noqa: E402


@pytest.mark.parametrize("fmt", ["TIFF", "WEBP", "GIF"])
def test_extra_formats_decode_to_the_same_rgb_pixels_and_the_app_still_refuses_them(tmp_path, fmt):
    arr = np.random.default_rng(0).integers(0, 256, (24, 32, 3), dtype=np.uint8)
    path = tmp_path / f"x.{fmt.lower()}"
    Image.fromarray(arr).save(path, format=fmt, **({"lossless": True} if fmt == "WEBP" else {}))
    image, got = bm.load_benchmark_image(path)
    assert got == fmt and image.mode == "RGB" and image.size == (32, 24)
    assert np.array_equal(np.asarray(image), np.asarray(Image.open(path).convert("RGB")))
    with pytest.raises(images.UnsupportedImage, match="unsupported format"):
        images.load_image(path.read_bytes())


def test_gif_uses_its_first_frame(tmp_path):
    frames = [Image.new("RGB", (8, 8), c) for c in ((255, 0, 0), (0, 0, 255))]
    frames[0].save(tmp_path / "a.gif", save_all=True, append_images=frames[1:])
    image, _ = bm.load_benchmark_image(tmp_path / "a.gif")
    assert image.getpixel((0, 0))[0] > 200


def test_exif_orientation_is_applied(tmp_path):
    exif = Image.Exif()
    exif[0x0112] = 6                                           # rotate 90° on display
    Image.new("RGB", (40, 20)).save(tmp_path / "r.jpg", exif=exif)
    assert bm.load_benchmark_image(tmp_path / "r.jpg")[0].size == (20, 40)


STUBS = {"probe": probe_stub, "dinolizer": dinolizer_stub}


def _params(root, **kw):
    p = {"root": str(root), "benchmarks": list(bm.ORDER), "models": ["probe", "dinolizer"], "limit": None,
         "seed": 0, "threshold": 0.5, "device": "cpu", "dtype": "fp32", "image_batch_size": 2,
         "probe_patch_batch_size": 8, "dinolizer_window_batch_size": 4}
    return {**p, **kw}


def _big_benchmark(root, **kw):
    """Images large enough for both stub models (PROBE needs a 336 px tile, DinoLizer 504 px windows)."""
    make_benchmark(root, **kw)
    for path in (root / "images").rglob("*.*"):
        img = Image.open(path).convert("RGB").resize((560, 520))
        img.save(path, format=Image.open(path).format)
    return root


def test_default_run_scores_both_models_probe_first(tmp_path):
    root = _big_benchmark(tmp_path / "b")
    items = bm.read_labels(root)
    summary = bm.evaluate(items, _params(root), lambda k: STUBS[k](), tmp_path / "out", log=lambda *_: None)
    pred = bm.load_predictions(tmp_path / "out" / "predictions.csv")
    assert list(pred["model"].unique()) == ["probe", "dinolizer"]
    assert len(pred) == 2 * len(items) and (pred["error"] == "").all()
    assert list(summary) == ["probe", "dinolizer"] and list(summary["probe"]) == ["core", "reddit", "cf", "all"]
    assert set(pred["format"]) == {"JPEG"}


def test_models_option_runs_one_model(tmp_path):
    root = _big_benchmark(tmp_path / "b")
    bm.evaluate(bm.read_labels(root), _params(root, models=["probe"]), lambda k: STUBS[k](), tmp_path / "out",
                log=lambda *_: None)
    assert set(bm.load_predictions(tmp_path / "out" / "predictions.csv")["model"]) == {"probe"}


def test_decode_error_is_recorded_and_excluded(tmp_path):
    root = _big_benchmark(tmp_path / "b")
    (root / "images" / "core" / "p-000000.jpg").write_bytes(b"not an image")
    summary = bm.evaluate(bm.read_labels(root), _params(root, models=["probe"]), lambda k: STUBS[k](),
                          tmp_path / "out", log=lambda *_: None)
    pred = bm.load_predictions(tmp_path / "out" / "predictions.csv")
    bad = pred[pred["file"] == "images/core/p-000000.jpg"].iloc[0]
    assert bad["error"].startswith("decode:") and pd.isna(bad["score"])
    assert summary["probe"]["core"]["counts"]["errors"] == 1
    assert summary["probe"]["core"]["counts"]["scored"] == 7


class _Interrupt(KeyboardInterrupt):
    pass


def test_resumed_run_skips_done_images_and_matches_an_uninterrupted_run(tmp_path):
    root = _big_benchmark(tmp_path / "b")
    items = bm.read_labels(root)
    params = _params(root, models=["probe"])
    full = bm.evaluate(items, params, lambda k: STUBS[k](), tmp_path / "full", log=lambda *_: None)

    class Flaky:
        def __init__(self):
            self.inner, self.calls = probe_stub(), 0

        def predict(self, image):
            self.calls += 1
            if self.calls == 6:
                raise _Interrupt
            return self.inner.predict(image)

    with pytest.raises(_Interrupt):
        bm.evaluate(items, params, lambda k: Flaky(), tmp_path / "part", log=lambda *_: None)
    assert len(bm.load_predictions(tmp_path / "part" / "predictions.csv")) == 5
    counter = {"n": 0}

    def counting(_):
        d = probe_stub()
        original = d.predict
        d.predict = lambda image: (counter.__setitem__("n", counter["n"] + 1), original(image))[1]
        return d

    resumed = bm.evaluate(items, params, counting, tmp_path / "part", resume=True, log=lambda *_: None)
    assert counter["n"] == len(items) - 5

    def without_cost(summary):        # time and memory differ between runs; everything else must not
        return {m: {k: {f: v for f, v in g.items() if f not in ("time_mean_s", "time_p95_s", "peak_mem_mb")}
                    for k, g in sets.items()} for m, sets in summary.items()}

    assert without_cost(resumed) == without_cost(full)


def test_resume_with_different_parameters_is_refused(tmp_path):
    root = _big_benchmark(tmp_path / "b")
    items = bm.read_labels(root)
    bm.evaluate(items, _params(root, models=["probe"]), lambda k: STUBS[k](), tmp_path / "out", log=lambda *_: None)
    with pytest.raises(bm.BenchmarkError, match="threshold 0.5 -> 0.7"):
        bm.evaluate(items, _params(root, models=["probe"], threshold=0.7), lambda k: STUBS[k](), tmp_path / "out",
                    resume=True, log=lambda *_: None)
    with pytest.raises(bm.BenchmarkError, match="already has predictions"):
        bm.evaluate(items, _params(root, models=["probe"]), lambda k: STUBS[k](), tmp_path / "out",
                    log=lambda *_: None)


def test_dry_run_scores_only_its_sample_and_writes_nothing(tmp_path):
    root = _big_benchmark(tmp_path / "b")
    items = bm.read_labels(root)
    calls = {"n": 0}

    def factory(key):
        d = STUBS[key]()
        original = d.predict
        d.predict = lambda image: (calls.__setitem__("n", calls["n"] + 1), original(image))[1]
        return d

    lines = []
    eta = bm.dry_run(items, _params(root), factory, log=lines.append)
    sample = len(bm.select(items, limit=bm.DRY_RUN_SAMPLE))      # up to 10 per benchmark
    assert calls["n"] == 2 * sample and set(eta) == {"probe", "dinolizer"}
    assert "Estimated total" in lines[-1] and not (tmp_path / "out").exists()


def test_parse_args_defaults_and_model_order():
    args = bm.parse_args([])
    assert args.models == ["probe", "dinolizer"] and args.limit is None and args.threshold == 0.5
    assert bm.parse_args(["--models", "dinolizer,probe"]).models == ["probe", "dinolizer"]
    params = bm.params_from(bm.parse_args(["--reddit", "--cf"]), "cpu")
    assert params["benchmarks"] == ["reddit", "cf"]
    with pytest.raises(SystemExit):
        bm.parse_args(["--models", "smaug"])


# --- results files -------------------------------------------------------------

def test_results_json_has_metrics_parameters_and_provenance(tmp_path):
    root = _big_benchmark(tmp_path / "b", formats=("jpg", "tif"))
    items = bm.select(bm.read_labels(root), ["core", "cf"])
    bm.evaluate(items, _params(root, benchmarks=["core", "cf"]), lambda k: STUBS[k](), tmp_path / "out",
                log=lambda *_: None)
    r = json.loads((tmp_path / "out" / "results.json").read_text())
    assert set(r) >= {"command", "parameters", "models", "data", "environment", "timing", "notes", "metrics"}
    assert r["parameters"]["threshold"] == 0.5 and r["parameters"]["benchmarks"] == ["core", "cf"]
    assert r["models"]["probe"]["checkpoints_sha256"] == {"probe.pth": "abc"}
    assert len(r["models"]["dinolizer"]["upstream"]["commit"]) == 40
    assert list(r["data"]) == ["core", "cf"]
    core = r["data"]["core"]
    assert core["dataset"] == "ComplexDataLab/OpenFake" and len(core["revision"]) == 40
    assert core["images"] == 8 and core["real"] == 3 and core["ai"] == 5
    assert core["formats"] == {"JPEG": 4, "TIFF": 4} and core["parquet_files"] == ["datasets/core/p.parquet"]
    assert r["environment"]["git_commit"] and "torch" in r["environment"]["packages"]
    assert r["timing"]["duration_s"] >= 0 and "internal research" in r["notes"]["licence"]
    assert set(r["metrics"]) == {"probe", "dinolizer"} and list(r["metrics"]["probe"]) == ["core", "cf", "all"]


def test_metrics_csv_and_predictions_agree_with_results_json(tmp_path):
    root = _big_benchmark(tmp_path / "b")
    items = bm.read_labels(root)
    bm.evaluate(items, _params(root), lambda k: STUBS[k](), tmp_path / "out", log=lambda *_: None)
    r = json.loads((tmp_path / "out" / "results.json").read_text())
    table = pd.read_csv(tmp_path / "out" / "metrics.csv")
    assert len(table) == 2 * 4                                     # 2 models x (3 benchmarks + all)
    for row in table.to_dict("records"):
        g = r["metrics"][row["model"]][row["benchmark"]]
        assert row["images"] == g["counts"]["images"]
        for key in ("accuracy", "recall", "roc_auc", "brier"):
            assert (pd.isna(row[key]) and g[key] is None) or row[key] == pytest.approx(g[key])
    pred = bm.load_predictions(tmp_path / "out" / "predictions.csv")
    for model in ("probe", "dinolizer"):
        c = r["metrics"][model]["all"]["counts"]
        assert c["tp"] + c["fp"] + c["tn"] + c["fn"] == c["scored"] == (pred["model"] == model).sum()



def test_time_per_image_excludes_its_batch_mates(tmp_path):
    """Regression: images decoded 4 at a time were timed from their own decode start,
    so each also counted the prediction time of the images before it."""
    import time as _time

    root = _big_benchmark(tmp_path / "b", sizes={"core": (2, 2)})

    class Slow:
        def __init__(self):
            self.inner = probe_stub()

        def predict(self, image):
            _time.sleep(0.2)
            return self.inner.predict(image)

    bm.evaluate(bm.read_labels(root), _params(root, models=["probe"], benchmarks=["core"], image_batch_size=4),
                lambda k: Slow(), tmp_path / "out", log=lambda *_: None)
    times = bm.load_predictions(tmp_path / "out" / "predictions.csv")["time_s"]
    assert times.max() < 0.35 and times.min() >= 0.2


def test_resume_note_only_for_images_of_the_same_model(tmp_path):
    root = _big_benchmark(tmp_path / "b")
    lines = []
    bm.evaluate(bm.read_labels(root), _params(root), lambda k: STUBS[k](), tmp_path / "out", log=lines.append)
    assert not any("resumed" in str(line) for line in lines)
