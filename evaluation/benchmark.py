"""Evaluate the detectors on the downloaded benchmarks (scripts/download_datasets.py).

    python -m evaluation.benchmark [--core] [--reddit] [--cf] [--models probe,dinolizer]
                                   [--limit N --seed S] [--threshold 0.5] [--dry-run] [--resume DIR]

Without --core/--reddit/--cf all three benchmarks are evaluated, in that order.
Results go to results/benchmark-<UTC timestamp>/ (gitignored). The benchmark
licences are non-commercial: results are for internal research and evaluation.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import gc
import json
import math
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from evaluation import benchmark_metrics
from forensics import REPO_ROOT
from forensics.images import SUPPORTED_FORMATS

ORDER = ("core", "reddit", "cf")
DEFAULT_ROOT = REPO_ROOT
LABELS = {"real": 0, "ai": 1}


class BenchmarkError(RuntimeError):
    """The benchmark data or the run setup is not usable; the command stops."""


@dataclass(frozen=True)
class Item:
    benchmark: str
    file: str              # relative to --root, inside images/
    label: int             # 1 = AI, 0 = real
    generator: str
    source_parquet: str
    row: int


def read_labels(root: Path) -> list[Item]:
    """Every row of labels.csv as an Item; paths must stay inside images/."""
    path = root / "labels.csv"
    if not path.exists():
        raise BenchmarkError(f"{path} not found: run scripts/download_datasets.py first")
    images = (root / "images").resolve()
    items = []
    with path.open(newline="") as fh:
        for r in csv.DictReader(fh):
            if not r["file"]:
                raise BenchmarkError(f"labels.csv: no image for {r['source_parquet']} row {r['row']}")
            target = (root / r["file"]).resolve()
            if not target.is_relative_to(images):
                raise BenchmarkError(f"labels.csv: {r['file']} is outside images/")
            if r["label"] not in LABELS:
                raise BenchmarkError(f"labels.csv: unknown label {r['label']!r} for {r['file']}")
            items.append(Item(r["benchmark"], r["file"], LABELS[r["label"]], r["generator"],
                              r["source_parquet"], int(r["row"])))
    return items


def select(items: list[Item], benchmarks: list[str] | None = None, limit: int | None = None,
           seed: int = 0) -> list[Item]:
    """Items of the chosen benchmarks (default all), in ORDER, optionally a stratified sample.

    With `limit`, each benchmark contributes `limit` images drawn with a fixed seed,
    keeping its real/AI ratio; the sample keeps the labels.csv order.
    """
    chosen = [b for b in ORDER if not benchmarks or b in benchmarks]
    out = []
    for key in chosen:
        group = [i for i in items if i.benchmark == key]
        if limit is not None and limit < len(group):
            rng = np.random.default_rng([seed, ORDER.index(key)])
            ai = [n for n, i in enumerate(group) if i.label == 1]
            real = [n for n, i in enumerate(group) if i.label == 0]
            n_ai = round(limit * len(ai) / len(group))
            n_ai = min(len(ai), max(limit - len(real), n_ai))
            keep = set(rng.choice(ai, n_ai, replace=False).tolist()) | \
                set(rng.choice(real, limit - n_ai, replace=False).tolist())
            group = [i for n, i in enumerate(group) if n in keep]
        out += group
    return out



# --- decoding -----------------------------------------------------------------

# The app accepts JPEG and PNG only; the benchmarks also contain TIFF, WebP and GIF
# (plan question 1 = a). Decoded here for the benchmark only, like images.load_image.
BENCHMARK_FORMATS = (*SUPPORTED_FORMATS, "TIFF", "WEBP", "GIF")


def load_benchmark_image(path: Path) -> tuple[Image.Image, str]:
    """(RGB image, source format): first frame, EXIF orientation applied, as images.load_image does."""
    image = Image.open(path)
    fmt = image.format
    if fmt not in BENCHMARK_FORMATS:
        raise ValueError(f"unsupported format {fmt}")
    image.seek(0)
    image.load()
    return ImageOps.exif_transpose(image).convert("RGB"), fmt


# --- scoring -----------------------------------------------------------------

MODELS = ("probe", "dinolizer")
SCORES: dict[str, Callable] = {
    "probe": lambda result: result.score,           # upstream P(AI-generated)
    "dinolizer": lambda result: result.max_score,   # highest local AI probability (image-level proxy)
}
# PROBE image scores from one prediction, in report order. `score` / `prediction` stay the mean (upstream).
PROBE_AGGREGATIONS: dict[str, Callable] = {
    "mean": lambda result: result.score,                       # sigmoid of the mean regular-tile logit
    "max_regular": lambda result: result.max_regular_score,    # highest regular-tile probability
    "max_all": lambda result: result.max_local_score,          # highest probability incl. edge tiles
    "weighted": lambda result: result.weighted_score,          # pixel-weighted score, whole image
    "avg_prob_weighted": lambda result: result.average_tile_probability,  # pixel-weighted mean probability
}
AGGREGATIONS = {"probe": tuple(PROBE_AGGREGATIONS), "dinolizer": ("max",)}
PRED_COLUMNS = ["model", "benchmark", "file", "label", "generator", "format", "score", "prediction",
                "error", "time_s", "peak_mem_mb", "n_tiles_regular", "n_tiles_edge", "coverage_pct",
                *(f"score_{a}" for a in PROBE_AGGREGATIONS), *(f"prediction_{a}" for a in PROBE_AGGREGATIONS)]
NUMERIC_COLUMNS = ("score", "time_s", "peak_mem_mb", "n_tiles_regular", "n_tiles_edge", "coverage_pct",
                   *(f"score_{a}" for a in PROBE_AGGREGATIONS))
TILE_COLUMNS = ["model", "benchmark", "file", "label", "generator", "tile", "kind", "x0", "y0", "x1", "y1",
                "logit", "probability", "padded", "weight"]
PROGRESS_EVERY = 25
# Parameters that must match to resume a run.
RESUME_KEYS = ("root", "benchmarks", "models", "limit", "seed", "threshold", "device", "dtype",
               "image_batch_size", "probe_patch_batch_size", "dinolizer_window_batch_size")


def done_pairs(predictions: Path) -> set[tuple[str, str]]:
    if not predictions.exists():
        return set()
    with predictions.open(newline="") as fh:
        return {(r["model"], r["file"]) for r in csv.DictReader(fh)}


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x)) if x >= 0 else math.exp(x) / (1.0 + math.exp(x))


def probe_columns(result, threshold: float) -> dict:
    """The extra predictions.csv columns of one PROBE result."""
    row = {"n_tiles_regular": len(result.tile_logits), "n_tiles_edge": len(result.edge_logits),
           "coverage_pct": round(result.coverage_pct, 4)}
    for name, fn in PROBE_AGGREGATIONS.items():
        score = float(fn(result))
        row[f"score_{name}"], row[f"prediction_{name}"] = score, int(score > threshold)
    return row


def tile_rows(item: Item, result) -> list[dict]:
    """One tiles.csv row per PROBE tile: regular in unfold order, then the edge tiles.

    Boxes are in the pixels of the image PROBE tiles (the repeat-padded one when `padded`).
    """
    size = result.tile_size
    return [{"model": "probe", "benchmark": item.benchmark, "file": item.file, "label": item.label,
             "generator": item.generator, "tile": n, "kind": kind, "x0": x, "y0": y, "x1": x + size,
             "y1": y + size, "logit": logit, "probability": _sigmoid(logit), "padded": int(result.padded),
             "weight": weight}
            for n, ((x, y, kind, logit), weight) in enumerate(zip(result.all_tiles, result.tile_weights))]


def trim_tiles(tiles: Path, done: set[tuple[str, str]]) -> None:
    """Drop tile rows of images without a prediction row (a crash between the two writes)."""
    if not tiles.exists():
        return
    with tiles.open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    kept = [r for r in rows if (r["model"], r["file"]) in done]
    if len(kept) != len(rows):
        with tiles.open("w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=TILE_COLUMNS)
            writer.writeheader()
            writer.writerows(kept)


def score_items(model: str, detector, items: list[Item], root: Path, threshold: float, predictions: Path,
                image_batch_size: int = 1, log=print) -> None:
    """Score every item not yet in `predictions` and append one row per image as it goes.

    Images are decoded `image_batch_size` at a time and scored one by one. PROBE also
    appends its tiles to tiles.csv next to `predictions`, each image's tiles right
    before its prediction row.
    """
    skip = done_pairs(predictions)
    tiles = predictions.parent / "tiles.csv"
    trim_tiles(tiles, skip)
    todo = [i for i in items if (model, i.file) not in skip]
    resumed = len(items) - len(todo)
    new_file = not predictions.exists()
    start, done = time.perf_counter(), 0
    new_tiles = not tiles.exists()
    with predictions.open("a", newline="") as fh, \
            (tiles.open("a", newline="") if model == "probe" else contextlib.nullcontext()) as tfh:
        writer = csv.DictWriter(fh, fieldnames=PRED_COLUMNS, restval="")
        tile_writer = csv.DictWriter(tfh, fieldnames=TILE_COLUMNS) if tfh else None
        if new_file:
            writer.writeheader()
        if tile_writer and new_tiles:
            tile_writer.writeheader()
            tfh.flush()
        for first in range(0, len(todo), image_batch_size):
            chunk = todo[first:first + image_batch_size]
            decoded = []
            for item in chunk:
                t0 = time.perf_counter()
                try:
                    image, fmt = load_benchmark_image(root / item.file)
                    decoded.append((item, image, fmt, None, time.perf_counter() - t0))
                except Exception as exc:  # noqa: BLE001 - recorded per image, the run continues
                    decoded.append((item, None, "", f"decode: {exc}", time.perf_counter() - t0))
            for item, image, fmt, error, decode_s in decoded:
                t0 = time.perf_counter()        # this image's own decode + predict time, never its batch-mates'

                row = {"model": model, "benchmark": item.benchmark, "file": item.file, "label": item.label,
                       "generator": item.generator, "format": fmt, "score": "", "prediction": "",
                       "error": error or "", "time_s": "", "peak_mem_mb": ""}
                if image is not None:
                    try:
                        result = detector.predict(image)
                        score = float(SCORES[model](result))
                        row.update(score=score, prediction=int(score > threshold),
                                   peak_mem_mb=result.run.peak_mem_mb if result.run else "")
                        if model == "probe":
                            row.update(probe_columns(result, threshold))
                            tile_writer.writerows(tile_rows(item, result))
                            tfh.flush()
                    except Exception as exc:  # noqa: BLE001
                        row["error"] = f"predict: {exc}"
                row["time_s"] = round(decode_s + time.perf_counter() - t0, 4)
                writer.writerow(row)
                fh.flush()
                done += 1
                if done % PROGRESS_EVERY == 0 or done == len(todo):
                    rate = done / max(time.perf_counter() - start, 1e-9)
                    eta = (len(todo) - done) / rate
                    log(f"  {model} {item.benchmark}: {done}/{len(todo)}  {rate:.2f} img/s  ETA {eta / 60:.1f} min")
    if resumed:
        log(f"  {model}: {resumed} images already scored (resumed)")


def load_predictions(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, keep_default_na=False, dtype={"error": str, "format": str, "generator": str})
    for col in NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def check_resume(out_dir: Path, params: dict) -> None:
    predictions = out_dir / "predictions.csv"
    if predictions.exists():
        with predictions.open(newline="") as fh:
            header = next(csv.reader(fh), [])
        missing = [c for c in PRED_COLUMNS if c not in header]
        if missing:
            raise BenchmarkError(f"{predictions} was written by an older version (missing columns: "
                                 f"{', '.join(missing)}); start a new run with another --out")
    saved = json.loads((out_dir / "run.json").read_text())["parameters"]
    changed = [k for k in RESUME_KEYS if saved.get(k) != params.get(k)]
    if changed:
        raise BenchmarkError("cannot resume with different parameters: " +
                             ", ".join(f"{k} {saved.get(k)!r} -> {params.get(k)!r}" for k in changed))


def evaluate(items: list[Item], params: dict, factory: Callable[[str], object], out_dir: Path,
             resume: bool = False, log=print) -> dict:
    """Score `items` with each model in turn (PROBE first), then summarise predictions.csv."""
    out_dir.mkdir(parents=True, exist_ok=True)
    if resume:
        check_resume(out_dir, params)
    else:
        if (out_dir / "predictions.csv").exists():
            raise BenchmarkError(f"{out_dir} already has predictions: use --resume or another --out")
        (out_dir / "run.json").write_text(json.dumps({"parameters": params}, indent=2))
    root = Path(params["root"])
    run_file = out_dir / "run.json"
    run = json.loads(run_file.read_text())
    run.setdefault("started", _now())
    run.setdefault("models", {})
    run_file.write_text(json.dumps(run, indent=2))
    for model in params["models"]:
        detector = factory(model)
        run["models"][model] = model_info(model, detector)
        run_file.write_text(json.dumps(run, indent=2))
        log(f"== {model}: {len(items)} images")
        score_items(model, detector, items, root, params["threshold"], out_dir / "predictions.csv",
                    params["image_batch_size"], log)
        del detector
        gc.collect()
    predictions = load_predictions(out_dir / "predictions.csv")
    summary = benchmark_metrics.summarise(predictions, params["threshold"], ORDER, AGGREGATIONS)
    write_results(out_dir, summary, run, items, predictions)
    return summary


# --- results files -----------------------------------------------------------

UPSTREAM_KEYS = {"probe": "PROBE", "dinolizer": "DINOLIZER"}
NOTES = {
    "labels": "1 = AI-generated (positive), 0 = real.",
    "probe_score": "PROBE-DINOv2, five image scores from the same tiles: mean = upstream P(AI-generated), "
                   "sigmoid of the mean regular-tile logit (the 'score' column); max_regular = highest "
                   "regular-tile probability; max_all = highest probability over regular and edge tiles; "
                   "weighted = pixel-weighted score over all tiles; avg_prob_weighted = pixel-weighted mean "
                   "tile probability (see pixel_weights).",
    "edge_tiles": "Edge tiles (our addition) cover the right/bottom strips the regular 336 px grid drops; "
                  "they count in max_all, weighted and avg_prob_weighted, never in the mean. Every tile is in "
                  "tiles.csv.",
    "pixel_weights": "weighted = sigmoid of the mean logit over all tiles and avg_prob_weighted = mean tile "
                     "probability, each tile weighted by the share of its pixels no earlier tile covers "
                     "(regular 1, right r/336, bottom b/336, corner rb/336^2; the weight column of tiles.csv), "
                     "so every pixel counts once. Our construction, information only: PROBE was trained and "
                     "evaluated with the mean.",
    "dinolizer_score": "DinoLizer: highest local AI probability of its full-resolution map, used as an "
                       "image-level proxy; DinoLizer is a localisation model.",
    "threshold": "Predictions use the threshold in parameters; best_f1_threshold is reported only, never applied.",
    "recall_at_fpr": "Highest recall among thresholds whose false positive rate is at most the target.",
    "undefined": "Metrics that are not defined for a slice (e.g. one class only) are null.",
    "pixels_only": "Models see decoded RGB pixels only; metadata such as C2PA manifests is never read.",
    "formats": "TIFF, WebP and GIF (first frame) are decoded for the benchmark only; the app accepts JPEG/PNG.",
    "licence": "Benchmark data is CC BY-NC 4.0 / CC BY-NC-SA 4.0: internal research and evaluation only; "
               "never shared with customers or used in a product.",
}
FLAT_KEYS = ("accuracy", "precision", "recall", "f1", "specificity", "fpr", "fnr", "balanced_accuracy", "mcc",
             "roc_auc", "average_precision", "recall_at_fpr_1pct", "recall_at_fpr_5pct", "best_f1_threshold",
             "best_f1", "brier", "mean_score_real", "mean_score_ai", "time_mean_s", "time_p95_s", "peak_mem_mb",
             "coverage_mean_pct")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def model_info(key: str, detector) -> dict:
    from forensics import gates, upstream

    up = getattr(upstream, UPSTREAM_KEYS[key])
    dtype = getattr(detector, "dtype", None)
    return {"name": getattr(detector, "name", key),
            "score": NOTES[f"{key}_score"],
            "checkpoints_sha256": dict(getattr(detector, "checksums", {})),
            "upstream": {"repo": up.url, "commit": up.commit},
            "device": getattr(detector, "device", None),
            "dtype": getattr(dtype, "name", str(dtype)),
            "licence_confirmed": gates.licence_confirmed()}


def data_info(items: list[Item], predictions: pd.DataFrame) -> dict:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import download_datasets as dd

    out = {}
    for key in ORDER:
        part = [i for i in items if i.benchmark == key]
        if not part:
            continue
        b = dd.BENCHMARKS[key]
        formats = predictions[predictions["benchmark"] == key].drop_duplicates("file")["format"]
        out[key] = {"name": b.name, "dataset": b.repo_id, "revision": b.revision, "licence": b.licence,
                    "parquet_files": sorted({i.source_parquet for i in part}),
                    "images": len(part), "real": sum(i.label == 0 for i in part), "ai": sum(i.label for i in part),
                    "formats": {str(k): int(v) for k, v in formats.replace("", "undecoded").value_counts().items()}}
    return out


def environment() -> dict:
    import os
    import platform
    import subprocess

    import PIL
    import sklearn
    import torch

    def git(*args):
        try:
            return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True,
                                  check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    return {"git_commit": git("rev-parse", "HEAD"), "git_branch": git("rev-parse", "--abbrev-ref", "HEAD"),
            "git_dirty": bool(git("status", "--porcelain")), "python": platform.python_version(),
            "platform": platform.platform(), "machine": platform.machine(),
            "packages": {"torch": torch.__version__, "numpy": np.__version__, "pandas": pd.__version__,
                         "pillow": PIL.__version__, "scikit-learn": sklearn.__version__},
            "omp_num_threads": os.environ.get("OMP_NUM_THREADS")}


def metrics_table(summary: dict) -> pd.DataFrame:
    rows = []
    for model, aggs in summary.items():
        for agg, sets in aggs.items():
            for name, g in sets.items():
                rows.append({"model": model, "aggregation": agg, "benchmark": name, **g["counts"],
                             **{k: g[k] for k in FLAT_KEYS}})
    return pd.DataFrame(rows)


def _clean(value):
    """NaN/inf (e.g. no memory reading) become None, so results.json stays valid JSON."""
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_clean(v) for v in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def write_results(out_dir: Path, summary: dict, run: dict, items: list[Item], predictions: pd.DataFrame) -> dict:
    finished = _now()
    started = run.get("started", finished)
    duration = (datetime.fromisoformat(finished) - datetime.fromisoformat(started)).total_seconds()
    results = {
        "command": " ".join(["python -m evaluation.benchmark", *sys.argv[1:]]) if sys.argv else None,
        "parameters": run["parameters"],
        "models": run.get("models", {}),
        "data": data_info(items, predictions),
        "environment": environment(),
        "timing": {"started": started, "finished": finished, "duration_s": duration},
        "notes": NOTES,
        "metrics": summary,
    }
    results = _clean(results)
    (out_dir / "results.json").write_text(json.dumps(results, indent=2, allow_nan=False))
    metrics_table(summary).to_csv(out_dir / "metrics.csv", index=False)
    return results


# --- command line ------------------------------------------------------------

DRY_RUN_SAMPLE = 10   # images per benchmark


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m evaluation.benchmark", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    for key, name in (("core", "OpenFake Core"), ("reddit", "OpenFake Reddit"), ("cf", "CommunityForensics")):
        parser.add_argument(f"--{key}", action="store_true", help=f"evaluate {name} (default: all three)")
    parser.add_argument("--models", default=",".join(MODELS), help="comma-separated: probe, dinolizer (default both)")
    parser.add_argument("--limit", type=int, help="stratified sample of N images per benchmark (default all)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threshold", type=float, default=0.5, help="decision threshold (upstream: 0.5)")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="folder with labels.csv and images/")
    parser.add_argument("--out", type=Path, help="results folder (default results/benchmark-<UTC>)")
    parser.add_argument("--resume", type=Path, metavar="DIR", help="continue an interrupted run in DIR")
    parser.add_argument("--dry-run", action="store_true", help="show the selection and an ETA, then stop")
    parser.add_argument("--device", choices=("auto", "mps", "cuda", "cpu"), default="auto")
    parser.add_argument("--dtype", choices=("fp32", "fp16"), default="fp32")
    parser.add_argument("--image-batch-size", type=int, default=4, help="images decoded at a time")
    parser.add_argument("--probe-patch-batch-size", type=int, default=8)
    parser.add_argument("--dinolizer-window-batch-size", type=int, default=4)
    args = parser.parse_args(argv)
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    unknown = [m for m in models if m not in MODELS]
    if unknown or not models:
        parser.error(f"--models: unknown {unknown}; choose from {', '.join(MODELS)}")
    args.models = [m for m in MODELS if m in models]        # PROBE first
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")
    if not 0.0 <= args.threshold <= 1.0:
        parser.error("--threshold must be between 0 and 1")
    return args


def params_from(args: argparse.Namespace, device: str) -> dict:
    return {
        "root": str(args.root.expanduser().resolve()),
        "benchmarks": [b for b in ORDER if getattr(args, b)] or list(ORDER),
        "models": args.models, "limit": args.limit, "seed": args.seed, "threshold": args.threshold,
        "device": device, "dtype": args.dtype, "image_batch_size": args.image_batch_size,
        "probe_patch_batch_size": args.probe_patch_batch_size,
        "dinolizer_window_batch_size": args.dinolizer_window_batch_size,
    }


def describe(items: list[Item]) -> str:
    lines = []
    for key in ORDER:
        part = [i for i in items if i.benchmark == key]
        if part:
            ai = sum(i.label for i in part)
            lines.append(f"  {key:<7} {len(part):>6} images  ({len(part) - ai} real, {ai} AI)")
    return "\n".join(lines)


def dry_run(items: list[Item], params: dict, factory: Callable[[str], object], log=print) -> dict[str, float]:
    """Time a small seeded sample per model and estimate the full run; nothing is written."""
    log(f"Selection ({len(items)} images):\n{describe(items)}")
    sample = select(items, limit=DRY_RUN_SAMPLE, seed=params["seed"])   # per benchmark: sizes differ a lot
    root, eta = Path(params["root"]), {}
    for model in params["models"]:
        detector = factory(model)
        seconds = []
        for item in sample:
            t0 = time.perf_counter()
            try:
                detector.predict(load_benchmark_image(root / item.file)[0])
            except Exception as exc:  # noqa: BLE001
                log(f"  {model}: {item.file}: {exc}")
            seconds.append(time.perf_counter() - t0)
        per_bench = {}
        for item, sec in zip(sample, seconds):
            per_bench.setdefault(item.benchmark, []).append(sec)
        eta[model] = sum(float(np.mean(per_bench[b])) * sum(i.benchmark == b for i in items) for b in per_bench)
        detail = ", ".join(f"{b} {np.mean(v):.1f} s" for b, v in per_bench.items())
        log(f"  {model}: {detail} per image ({len(sample)} sampled) -> about {eta[model] / 3600:.1f} h")
        del detector
        gc.collect()
    log(f"Estimated total: {sum(eta.values()) / 3600:.1f} h (dry run: nothing written)")
    return eta


def headline(summary: dict) -> str:
    lines = [f"{'model':<10} {'score':<17} {'set':<7} {'n':>6} {'acc':>6} {'prec':>6} {'recall':>6} {'F1':>6} "
             f"{'AUC':>6} {'R@5%FPR':>8} {'cover%':>7}"]

    def f(v):
        return "   n/a" if v is None else f"{v:6.3f}"

    for model, aggs in summary.items():
        for name in next(iter(aggs.values()), {}):              # per set, the model's scores together
            for agg, sets in aggs.items():
                g = sets[name]
                cover = "    n/a" if g.get("coverage_mean_pct") is None else f"{g['coverage_mean_pct']:7.1f}"
                lines.append(f"{model:<10} {agg:<17} {name:<7} {g['counts']['scored']:>6} {f(g['accuracy'])} "
                             f"{f(g['precision'])} {f(g['recall'])} {f(g['f1'])} {f(g['roc_auc'])}   "
                             f"{f(g['recall_at_fpr_5pct'])} {cover}")
    return "\n".join(lines)


def build_detector(key: str, params: dict):
    from forensics.registry import Settings, build

    settings = Settings(device=params["device"], dtype=params["dtype"],
                        image_batch_size=params["image_batch_size"],
                        probe_patch_batch_size=params["probe_patch_batch_size"],
                        dinolizer_window_batch_size=params["dinolizer_window_batch_size"])
    detector = build(key, settings).detector
    if not detector.available:
        raise BenchmarkError(f"{key} unavailable: {detector.unavailable_reason}")
    return detector


def main(argv: list[str] | None = None) -> int:
    from forensics import gates, runtime

    args = parse_args(argv)
    runtime.go_offline()
    try:
        gates.require_for_source("public")           # public benchmark images: no customer data
        params = params_from(args, runtime.select_device(args.device))
        root = Path(params["root"])
        items = select(read_labels(root), params["benchmarks"], args.limit, args.seed)
        if not items:
            raise BenchmarkError("no images selected")

        def factory(key):
            return build_detector(key, params)

        if args.dry_run:
            dry_run(items, params, factory)
            return 0
        out_dir = (args.resume or args.out or
                   REPO_ROOT / "results" / f"benchmark-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}")
        print(f"Selection ({len(items)} images) -> {out_dir}\n{describe(items)}")
        out_dir = out_dir.expanduser()
        summary = evaluate(items, params, factory, out_dir, resume=args.resume is not None)
    except (BenchmarkError, gates.GateClosed) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(headline(summary))
    print(f"written: {out_dir / 'results.json'}, metrics.csv, predictions.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
