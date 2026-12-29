"""Record DinoLizer full-resolution probability maps as a bit-identity baseline.

    python scripts/record_dinolizer_baseline.py [--out DIR] [--images DIR] [--device cpu]

Runs the current adapter on every image (default: the upstream image_examples)
and stores each heatmap returned by DinolizerDetector.predict() as <name>.npy,
with its SHA-256 in manifest.json. tests/test_baseline_dinolizer.py later checks
that post-processing changes left these maps bit-identical. The baseline is
stored outside the repository. Run with the same OMP_NUM_THREADS as the check,
because CPU thread count can change floating-point summation order.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from forensics import REPO_ROOT, runtime  # noqa: E402
from forensics.images import load_image  # noqa: E402
from forensics.upstream import DINOLIZER, checkout_dir  # noqa: E402

DEFAULT_OUT = Path.home() / "claim-forensics-data" / "baselines" / "dinolizer-display"
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg")


def image_paths(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)


def digest(heatmap: np.ndarray) -> str:
    arr = np.ascontiguousarray(heatmap, dtype=np.float32)
    return hashlib.sha256(arr.tobytes() + repr(arr.shape).encode()).hexdigest()


def heatmaps(detector, paths: list[Path]):
    for path in paths:
        yield path.name, detector.predict(load_image(path.read_bytes())).heatmap


def _commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def record(detector, paths: list[Path], out: Path) -> dict:
    if out.resolve().is_relative_to(REPO_ROOT.resolve()):
        raise ValueError(f"baseline must be stored outside the repository: {out}")
    out.mkdir(parents=True, exist_ok=True)
    entries = {}
    for name, heatmap in heatmaps(detector, paths):
        np.save(out / f"{name}.npy", heatmap.astype(np.float32, copy=False))
        entries[name] = {"sha256": digest(heatmap), "shape": list(heatmap.shape)}
    manifest = {"device": detector.device, "dtype": detector.dtype.name,
                "omp_num_threads": os.environ.get("OMP_NUM_THREADS", ""),
                "commit": _commit(), "images": entries}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def compare(detector, paths: list[Path], out: Path) -> dict[str, str]:
    """Image name -> mismatch description; empty when every map is bit-identical."""
    manifest = json.loads((out / "manifest.json").read_text())
    problems = {}
    seen = set()
    for name, heatmap in heatmaps(detector, paths):
        seen.add(name)
        entry = manifest["images"].get(name)
        if entry is None:
            problems[name] = "not in baseline"
            continue
        stored = np.load(out / f"{name}.npy")
        if digest(stored) != entry["sha256"]:
            problems[name] = "stored baseline file does not match its recorded hash"
        elif not np.array_equal(stored, heatmap):
            diff = float(np.abs(stored - heatmap).max()) if stored.shape == heatmap.shape else float("nan")
            problems[name] = f"heatmap differs (shape {heatmap.shape} vs {stored.shape}, max |diff| {diff:.3g})"
    for name in manifest["images"].keys() - seen:
        problems[name] = "baseline image not processed"
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--images", type=Path, default=None, help="default: upstream image_examples")
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    args = parser.parse_args(argv)
    runtime.go_offline()
    from forensics.dinolizer import DinolizerDetector

    detector = DinolizerDetector(device=args.device, dtype="fp32")
    if not detector.available:
        print(f"DinoLizer unavailable: {detector.unavailable_reason}", file=sys.stderr)
        return 1
    paths = image_paths(args.images or checkout_dir(DINOLIZER) / "image_examples")
    manifest = record(detector, paths, args.out.expanduser())
    print(f"recorded {len(manifest['images'])} maps in {args.out} ({manifest['device']}, {manifest['dtype']}, "
          f"OMP_NUM_THREADS={manifest['omp_num_threads'] or 'unset'})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
