"""Measure how PROBE tile probabilities react where an edit is known to be.

    python scripts/measure_probe_tiles.py --images DIR --masks DIR --out FILE.csv [--device mps]

For every image with a mask (same file name in --masks, or <stem>_mask.png),
it reports the PROBE image score, the highest tile probability, the tiles
that contain edited pixels with their best probability and rank among all
tiles, and how many edited pixels fall in the strips PROBE never analyses.
A measurement, not a test: tile scores are our addition, not upstream.
Output is written outside the repository.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from forensics import REPO_ROOT, runtime  # noqa: E402
from forensics.images import load_image  # noqa: E402
from forensics.tiles import tile_boxes  # noqa: E402

IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg")
COLUMNS = ["image", "width", "height", "tiles", "padded", "image_score", "max_tile_score",
           "edit_px", "edit_unanalysed_px", "edit_tiles", "edit_tile_max_prob", "edit_tile_best_rank",
           "edit_tile_is_highest"]


def find_mask(image: Path, masks: Path) -> Path | None:
    for candidate in (masks / image.name, masks / f"{image.stem}_mask.png"):
        if candidate.exists() and candidate != image:
            return candidate
    return None


def pairs(images: Path, masks: Path) -> list[tuple[Path, Path]]:
    out = []
    for path in sorted(images.iterdir()):
        if path.suffix.lower() in IMAGE_SUFFIXES and not path.stem.endswith("_mask"):
            mask = find_mask(path, masks)
            if mask is not None:
                out.append((path, mask))
    return out


def load_mask(path: Path, size: tuple[int, int]) -> np.ndarray:
    mask = Image.open(path).convert("L")
    if mask.size != size:
        mask = mask.resize(size, Image.NEAREST)
    return np.asarray(mask) > 0


def measure(detector, image_path: Path, mask_path: Path) -> dict:
    image = load_image(image_path.read_bytes())
    result = detector.predict(image)
    mask = load_mask(mask_path, image.size)
    scores = result.tile_scores
    inside = [int(mask[y0:y1, x0:x1].sum()) for x0, y0, x1, y1 in tile_boxes(result)]
    edit_tiles = [i for i, n in enumerate(inside) if n]
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    rank = {tile: position + 1 for position, tile in enumerate(order)}
    best = min(edit_tiles, key=lambda i: rank[i]) if edit_tiles else None
    return {
        "image": image_path.name, "width": image.width, "height": image.height,
        "tiles": len(scores), "padded": result.padded,
        "image_score": round(result.score, 6), "max_tile_score": round(result.max_tile_score, 6),
        "edit_px": int(mask.sum()), "edit_unanalysed_px": int(mask.sum()) - sum(inside),
        "edit_tiles": len(edit_tiles),
        "edit_tile_max_prob": "" if best is None else round(scores[best], 6),
        "edit_tile_best_rank": "" if best is None else rank[best],
        "edit_tile_is_highest": "" if best is None else rank[best] == 1,
    }


def write(rows: list[dict], out: Path) -> None:
    if out.resolve().is_relative_to(REPO_ROOT.resolve()):
        raise ValueError(f"measurement output must be stored outside the repository: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--masks", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    args = parser.parse_args(argv)
    runtime.go_offline()
    from forensics.probe import ProbeDetector

    detector = ProbeDetector(device=args.device, dtype="fp32")
    if not detector.available:
        print(f"PROBE unavailable: {detector.unavailable_reason}", file=sys.stderr)
        return 1
    rows = []
    for image, mask in pairs(args.images.expanduser(), args.masks.expanduser()):
        rows.append(measure(detector, image, mask))
        print(",".join(str(rows[-1][c]) for c in COLUMNS), flush=True)
    write(rows, args.out.expanduser())
    print(f"{len(rows)} images measured -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
