"""Smoke benchmark and FP16 validation.

    python -m forensics.smoke --images <dir> [--device mps|cuda|cpu|both] [--models probe,dinolizer]
    python -m forensics.smoke --images <dir> --validate-fp16      # >= 8 reference images, on the GPU

Prints device, dtype, load time/memory, per-image time and peak memory, and
the GPU-vs-CPU difference (MPS or CUDA). --device both runs every available
GPU and the CPU. --validate-fp16 compares FP16 with FP32 per image
and writes models/fp16_validation.json; FP16 can be enabled only if it passed.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

import numpy as np
import torch

from forensics import MODELS_DIR, runtime
from forensics.images import UnsupportedImage, load_image
from forensics.registry import MODEL_KEYS, Settings, build
from forensics.results import DinolizerResult, ProbeResult, mask_iou

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")
MIN_FP16_IMAGES = 8
PROBE_FP16_TOL = 0.01
DINOLIZER_FP16_IOU = 0.98
DINOLIZER_FP16_MEAN_TOL = 0.02


def read_images(folder: Path) -> list[tuple[str, object]]:
    out = []
    for path in sorted(folder.iterdir()):
        if path.suffix.lower() in IMAGE_SUFFIXES:
            try:
                out.append((path.name, load_image(path.read_bytes())))
            except UnsupportedImage as exc:
                print(f"skip {path.name}: {exc}")
    return out


def difference(a, b) -> dict:
    """Per-image difference between two results of the same model."""
    if isinstance(a, ProbeResult):
        return {"score_abs_diff": abs(a.score - b.score)}
    if isinstance(a, DinolizerResult):
        return {"heatmap_mean_abs_diff": float(np.abs(a.heatmap - b.heatmap).mean()),
                "mask_iou": mask_iou(a.mask, b.mask)}
    raise TypeError(type(a))


def run(detector, images) -> dict[str, object]:
    return {name: detector.predict(image) for name, image in images}


def benchmark_rows(key: str, loaded, results: dict) -> list[dict]:
    rows = []
    for name, result in results.items():
        rows.append({"model": key, "image": name, "device": result.run.device, "dtype": result.run.dtype,
                     "load_s": round(loaded.load_s, 2), "time_s": round(result.run.time_s, 3),
                     "peak_mem_mb": round(result.run.peak_mem_mb, 1), "mem_source": result.run.mem_source})
    return rows


def as_fp16(detector) -> None:
    """Switch a loaded FP32 detector to FP16 for a validation run only."""
    detector.model = detector.model.to(dtype=torch.float16)
    detector.dtype = runtime.DtypeDecision("fp16", "validation run")


def validate_fp16(key: str, detector, images) -> dict:
    """Compare FP16 with FP32 on every image; return the report for this model."""
    if len(images) < MIN_FP16_IMAGES:
        raise ValueError(f"FP16 validation needs at least {MIN_FP16_IMAGES} images, got {len(images)}")
    fp32 = run(detector, images)
    as_fp16(detector)
    try:
        fp16 = run(detector, images)
    except RuntimeError as exc:  # unsupported op in fp16 on this device
        return {"passed": False, "error": str(exc), "n_images": len(images)}
    diffs = {name: difference(fp32[name], fp16[name]) for name in fp32}
    if key == "probe":
        worst = max(d["score_abs_diff"] for d in diffs.values())
        passed = worst <= PROBE_FP16_TOL
        summary = {"max_score_abs_diff": worst}
    else:
        worst_mean = max(d["heatmap_mean_abs_diff"] for d in diffs.values())
        worst_iou = min(d["mask_iou"] for d in diffs.values())
        passed = worst_mean <= DINOLIZER_FP16_MEAN_TOL and worst_iou >= DINOLIZER_FP16_IOU
        summary = {"max_heatmap_mean_abs_diff": worst_mean, "min_mask_iou": worst_iou}
    return {"passed": passed, "n_images": len(images), "device": detector.device,
            "checksums": detector.checksums, "date": dt.date.today().isoformat(), **summary, "per_image": diffs}


def write_validation(reports: dict, models_dir: Path = MODELS_DIR) -> Path:
    path = models_dir / runtime.FP16_VALIDATION_FILE
    existing = json.loads(path.read_text()) if path.exists() else {}
    existing.update(reports)
    path.write_text(json.dumps(existing, indent=2) + "\n")
    return path


def print_table(rows: list[dict]) -> None:
    if not rows:
        return
    cols = list(rows[0])
    widths = {c: max(len(c), *(len(str(r[c])) for r in rows)) for c in cols}
    print("  ".join(c.ljust(widths[c]) for c in cols))
    for r in rows:
        print("  ".join(str(r[c]).ljust(widths[c]) for c in cols))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--device", choices=("mps", "cuda", "cpu", "both"), default="both")
    parser.add_argument("--models", default=",".join(MODEL_KEYS))
    parser.add_argument("--dtype", choices=("fp32", "fp16"), default="fp32")
    parser.add_argument("--probe-patch-batch-size", type=int, default=8)
    parser.add_argument("--dinolizer-window-batch-size", type=int, default=4)
    parser.add_argument("--validate-fp16", action="store_true")
    args = parser.parse_args(argv)

    runtime.go_offline()
    images = read_images(args.images)
    if not images:
        print(f"no JPEG/PNG images in {args.images}")
        return 1
    keys = [k.strip() for k in args.models.split(",") if k.strip()]
    available = runtime.available_devices()
    devices = available if args.device == "both" else [d for d in [args.device] if d in available]
    if not devices:
        print(f"device {args.device} is not available here; available: {', '.join(available)}")
        return 1

    def settings(device, dtype):
        return Settings(device=device, dtype=dtype, probe_patch_batch_size=args.probe_patch_batch_size,
                        dinolizer_window_batch_size=args.dinolizer_window_batch_size)

    if args.validate_fp16:
        device = devices[0]
        reports = {}
        for key in keys:
            loaded = build(key, settings(device, "fp32"))
            if not loaded.detector.available:
                print(f"{key}: unavailable: {loaded.detector.unavailable_reason}")
                return 1
            reports[key] = validate_fp16(key, loaded.detector, images)
            del loaded
            runtime.free_memory()
            print(f"{key}: FP16 {'PASSED' if reports[key]['passed'] else 'FAILED'} "
                  f"{ {k: v for k, v in reports[key].items() if k.startswith(('max_', 'min_', 'error'))} }")
        print(f"written: {write_validation(reports)}")
        return 0 if all(r["passed"] for r in reports.values()) else 1

    rows, per_device = [], {}
    for device in devices:
        for key in keys:
            loaded = build(key, settings(device, args.dtype))
            if not loaded.detector.available:
                print(f"{key} on {device}: unavailable: {loaded.detector.unavailable_reason}")
                continue
            print(f"{key} on {device}: loaded in {loaded.load_s:.1f}s ({loaded.load_mem_mb:.0f} MB), "
                  f"dtype {loaded.detector.dtype.name} ({loaded.detector.dtype.reason})")
            per_device[(key, device)] = run(loaded.detector, images)
            rows += benchmark_rows(key, loaded, per_device[(key, device)])
            del loaded                      # free before the next model loads (small GPUs)
            runtime.free_memory()
    print_table(rows)
    for key in keys:
        for gpu in ("mps", "cuda"):
            if (key, gpu) in per_device and (key, "cpu") in per_device:
                accelerated, cpu = per_device[(key, gpu)], per_device[(key, "cpu")]
                print(f"\n{key}: {gpu.upper()} vs CPU")
                for name in accelerated:
                    print(f"  {name}: {difference(cpu[name], accelerated[name])}")
    return 0 if rows else 1


if __name__ == "__main__":
    raise SystemExit(main())
