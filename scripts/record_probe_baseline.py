"""Record PROBE scores and logits as a bit-identity baseline.

    python scripts/record_probe_baseline.py [--out FILE] [--images DIR] [--device cpu]

Runs the current adapter on every image under DIR (default: the parity set,
~/claim-forensics-data/parity, searched recursively) and stores the exact
score and logit per image in a JSON file outside the repository.
tests/test_baseline_probe.py later checks that a post-processing change left
them bit-identical. Run with the same OMP_NUM_THREADS as the check.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from forensics import REPO_ROOT, runtime  # noqa: E402
from forensics.images import load_image  # noqa: E402

DEFAULT_IMAGES = Path.home() / "claim-forensics-data" / "parity"
DEFAULT_OUT = Path.home() / "claim-forensics-data" / "baselines" / "probe-tiles" / "probe_scores.json"
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg")


def image_paths(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)


def scores(detector, paths: list[Path], root: Path) -> dict[str, dict]:
    """Relative path -> exact score and logit (repr keeps every bit of a float)."""
    out = {}
    for path in paths:
        result = detector.predict(load_image(path.read_bytes()))
        out[str(path.relative_to(root))] = {"score": repr(result.score), "logit": repr(result.logit)}
    return out


def _commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def record(detector, images: Path, out: Path) -> dict:
    if out.resolve().is_relative_to(REPO_ROOT.resolve()):
        raise ValueError(f"baseline must be stored outside the repository: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    baseline = {"device": detector.device, "dtype": detector.dtype.name,
                "omp_num_threads": os.environ.get("OMP_NUM_THREADS", ""), "commit": _commit(),
                "images": scores(detector, image_paths(images), images)}
    out.write_text(json.dumps(baseline, indent=2) + "\n")
    return baseline


def compare(detector, images: Path, out: Path) -> dict[str, str]:
    """Image -> mismatch description; empty when every score and logit is bit-identical."""
    baseline = json.loads(out.read_text())["images"]
    current = scores(detector, image_paths(images), images)
    problems = {}
    for name in baseline.keys() | current.keys():
        if name not in current:
            problems[name] = "baseline image not processed"
        elif name not in baseline:
            problems[name] = "not in baseline"
        elif current[name] != baseline[name]:
            problems[name] = f"changed: {baseline[name]} -> {current[name]}"
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--images", type=Path, default=DEFAULT_IMAGES)
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    args = parser.parse_args(argv)
    runtime.go_offline()
    from forensics.probe import ProbeDetector

    detector = ProbeDetector(device=args.device, dtype="fp32")
    if not detector.available:
        print(f"PROBE unavailable: {detector.unavailable_reason}", file=sys.stderr)
        return 1
    baseline = record(detector, args.images.expanduser(), args.out.expanduser())
    print(f"recorded {len(baseline['images'])} PROBE scores in {args.out} ({baseline['device']}, "
          f"{baseline['dtype']}, OMP_NUM_THREADS={baseline['omp_num_threads'] or 'unset'})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
