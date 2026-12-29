"""Evaluate a local dataset directory.

    python -m evaluation.run --dataset <dir> --source public|customer --out results.csv [--summary summary.csv]

The dataset path is read at runtime only; nothing is copied or cached.
--source customer additionally requires the customer-data gate.
"""
from __future__ import annotations

import argparse
import io
from pathlib import Path
from typing import Callable

import pandas as pd

from evaluation import metrics
from evaluation.dataset import Scan, scan
from forensics import batch, gates, runtime
from forensics.registry import MODEL_KEYS, Settings, build


def evaluate(dataset: Scan, detectors: dict, source: str, image_batch_size: int = 4,
             on_progress: Callable[[int, int], None] | None = None) -> pd.DataFrame:
    """Per-image results with category, manipulation type and localisation metrics."""
    gates.require_for_source(source)
    rows, total, done = [], len(dataset.entries), 0
    for chunk in batch.chunks(dataset.entries, image_batch_size):
        files = [(e.path.name, e.path.read_bytes()) for e in chunk]
        items = batch.process(files, detectors, image_batch_size, keep_full_heatmap=True)
        for entry, item in zip(chunk, items):
            item.extra = {"category": entry.category, "manipulation_type": entry.manipulation_type,
                          "path": str(entry.path.relative_to(dataset.root))}
            if entry.mask_path is not None and item.width:
                try:
                    gt = metrics.load_mask(entry.mask_path, (item.width, item.height))
                    item.extra["gt_area_pct"] = float(gt.mean() * 100.0)
                    if item.dinolizer is not None:
                        item.extra.update(metrics.localisation(item.dinolizer.mask, gt))
                except (OSError, ValueError) as exc:
                    item.errors.append(f"mask: {exc}")
            rows.append(batch.row(item))
            item.shrink_arrays()
            done += 1
            if on_progress:
                on_progress(done, total)
    return pd.DataFrame(rows)


def summary_csv(tables: dict[str, pd.DataFrame]) -> bytes:
    """All summary tables in one CSV, separated by a 'table' column."""
    frames = [t.assign(table=name)[["table", *t.columns]] for name, t in tables.items() if not t.empty]
    buf = io.StringIO()
    if frames:
        pd.concat(frames, ignore_index=True).to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--source", choices=("public", "customer"), required=True,
                        help="'customer' needs the customer-data gate as well as the licence gate")
    parser.add_argument("--out", type=Path, required=True, help="per-image CSV")
    parser.add_argument("--summary", type=Path, help="summary CSV (default: <out>_summary.csv)")
    parser.add_argument("--models", default=",".join(MODEL_KEYS))
    parser.add_argument("--device", choices=("auto", "mps", "cuda", "cpu"), default="auto")
    parser.add_argument("--dtype", choices=("fp32", "fp16"), default="fp32")
    parser.add_argument("--image-batch-size", type=int, default=4)
    parser.add_argument("--probe-patch-batch-size", type=int, default=8)
    parser.add_argument("--dinolizer-window-batch-size", type=int, default=4)
    args = parser.parse_args(argv)

    runtime.go_offline()
    try:
        gates.require_for_source(args.source)
    except gates.GateClosed as exc:
        print(f"Refused: {exc}")
        return 2
    dataset = scan(args.dataset)
    for name in dataset.missing:
        print(f"note: no {name}/ folder, skipped")
    for note in dataset.notes:
        print(f"note: {note}")
    if not dataset.entries:
        print("no images found")
        return 1
    settings = Settings(device=runtime.select_device(args.device), dtype=args.dtype,
                        image_batch_size=args.image_batch_size,
                        probe_patch_batch_size=args.probe_patch_batch_size,
                        dinolizer_window_batch_size=args.dinolizer_window_batch_size)
    detectors = {}
    for key in [k.strip() for k in args.models.split(",") if k.strip()]:
        detector = build(key, settings).detector
        if detector.available:
            detectors[key] = detector
        else:
            print(f"{key} unavailable: {detector.unavailable_reason}")
    if not detectors:
        return 1
    per_image = evaluate(dataset, detectors, args.source, settings.image_batch_size,
                         on_progress=lambda d, t: print(f"\r{d}/{t}", end="", flush=True))
    print()
    args.out.write_bytes(batch.to_csv(per_image.to_dict("records")))
    tables = metrics.summarise(per_image)
    summary_path = args.summary or args.out.with_name(args.out.stem + "_summary.csv")
    summary_path.write_bytes(summary_csv(tables))
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        for name, table in tables.items():
            if not table.empty:
                print(f"\n== {name}\n{table.to_string(index=False)}")
    print(f"\nwritten: {args.out}, {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
