"""Evaluate the detectors on the downloaded benchmarks (scripts/download_datasets.py).

    python -m evaluation.benchmark [--core] [--reddit] [--cf] [--models probe,dinolizer]
                                   [--limit N --seed S] [--threshold 0.5] [--dry-run] [--resume DIR]

Without --core/--reddit/--cf all three benchmarks are evaluated, in that order.
Results go to results/benchmark-<UTC timestamp>/ (gitignored). The benchmark
licences are non-commercial: results are for internal research and evaluation.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from forensics import REPO_ROOT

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

