"""Measure how PROBE tile probabilities react where an edit is known to be.

    python scripts/measure_probe_tiles.py --images DIR --masks DIR --out FILE.csv [--device mps] [--unmasked]
    python scripts/measure_probe_tiles.py --make-blind-strips OUT_DIR --images PHOTOS \
        --ai-source AI_IMAGE --ai-mask AI_MASK

For every image with a mask (same file name in --masks, or <stem>_mask.png),
it reports the PROBE image score, the highest probability over regular and
edge tiles, the tiles that contain edited pixels with their best probability,
rank and kind, and the time the edge tiles add. With --unmasked, images
without a mask (genuine photos) are measured too, with empty edit columns.

--make-blind-strips writes copies of the photos with AI-generated pixels
(cut from the --ai-mask region of --ai-source) placed entirely inside the
strip upstream's unfold drops, plus their masks: a thin strip and a block.

A measurement, not a test: tile scores and edge tiles are our addition, not
upstream. Output is written outside the repository.
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from forensics import REPO_ROOT, runtime  # noqa: E402
from forensics.images import load_image  # noqa: E402

IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg")
CROP = 336
COLUMNS = ["image", "width", "height", "tiles", "edge_tiles", "padded", "image_score", "max_regular_score",
           "max_local_score", "max_local_kind", "edit_px", "edit_outside_upstream_px", "edit_uncovered_px",
           "edit_tiles", "edit_tile_max_prob", "edit_tile_best_rank", "edit_tile_best_kind",
           "edit_tile_is_highest", "time_regular_s", "time_all_s", "extra_time_s"]
STRIP = (200, 6)     # thin scratch-like strip, long side along the blind strip
BLOCK = (160, 160)   # object-sized block


def blind_strip_place(width: int, height: int, size: tuple[int, int]) -> tuple[int, int, int, int] | None:
    """(x0, y0, x1, y1) of a `size` box (long side first) entirely inside the dropped remainder.

    Uses the wider of the bottom and right remainders, centred along it, with
    a margin from the regular tiles; None if the box does not fit.
    """
    bottom, right = height % CROP, width % CROP
    long_side, short_side = size
    if bottom >= right:
        if bottom < short_side + 8 or width < long_side:
            return None
        y0 = height - bottom + (bottom - short_side) // 2
        x0 = (width - long_side) // 2
        return x0, y0, x0 + long_side, y0 + short_side
    if right < short_side + 8 or height < long_side:
        return None
    x0 = width - right + (right - short_side) // 2
    y0 = (height - long_side) // 2
    return x0, y0, x0 + short_side, y0 + long_side


def ai_patch(source: Image.Image, mask: np.ndarray, size: tuple[int, int]) -> Image.Image:
    """A size[0] x size[1] crop of `source` lying entirely inside the AI-generated `mask`."""
    w, h = size
    integral = np.pad(mask.astype(np.int64), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    full = integral[h:, w:] - integral[:-h, w:] - integral[h:, :-w] + integral[:-h, :-w]
    ys, xs = np.nonzero(full == w * h)
    if not len(ys):
        raise ValueError(f"no {w}x{h} area fully inside the AI mask")
    i = len(ys) // 2
    return source.convert("RGB").crop((xs[i], ys[i], xs[i] + w, ys[i] + h))


def make_blind_strips(photos: Path, ai_source: Path, ai_mask: Path, out_dir: Path) -> list[Path]:
    """Copies of each photo with AI pixels inside the former blind strip, and their masks."""
    if out_dir.resolve().is_relative_to(REPO_ROOT.resolve()):
        raise ValueError(f"measurement inputs must be stored outside the repository: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    source = load_image(ai_source.read_bytes())
    mask = load_mask(ai_mask, source.size)
    written = []
    for path in sorted(photos.iterdir()):
        if path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        photo = load_image(path.read_bytes()).convert("RGB")
        for name, size in (("blind-strip", STRIP), ("blind-block", BLOCK)):
            box = blind_strip_place(*photo.size, size)
            if box is None:
                continue
            x0, y0, x1, y1 = box
            patch = ai_patch(source, mask, (x1 - x0, y1 - y0) if x1 - x0 <= source.width else size)
            edited = photo.copy()
            edited.paste(patch, (x0, y0))
            edit_mask = Image.new("L", photo.size, 0)
            edit_mask.paste(255, box)
            stem = f"{path.stem}_{name}"
            edited.save(out_dir / f"{stem}.png")
            edit_mask.save(out_dir / f"{stem}_mask.png")
            written.append(out_dir / f"{stem}.png")
    return written


def find_mask(image: Path, masks: Path) -> Path | None:
    for candidate in (masks / image.name, masks / f"{image.stem}_mask.png"):
        if candidate.exists() and candidate != image:
            return candidate
    return None


def pairs(images: Path, masks: Path | None, unmasked: bool = False) -> list[tuple[Path, Path | None]]:
    out = []
    for path in sorted(images.iterdir()):
        if path.suffix.lower() in IMAGE_SUFFIXES and not path.stem.endswith("_mask"):
            mask = find_mask(path, masks) if masks is not None else None
            if mask is not None or unmasked:
                out.append((path, mask))
    return out


def load_mask(path: Path, size: tuple[int, int]) -> np.ndarray:
    mask = Image.open(path).convert("L")
    if mask.size != size:
        mask = mask.resize(size, Image.NEAREST)
    return np.asarray(mask) > 0


def _timed(fn):
    start = time.perf_counter()
    value = fn()
    return value, time.perf_counter() - start


def measure(detector, image_path: Path, mask_path: Path | None) -> dict:
    import torch

    from forensics import probe

    image = load_image(image_path.read_bytes())
    result, time_all = _timed(lambda: detector.predict(image))
    with torch.no_grad():
        _, time_regular = _timed(lambda: detector.patch_logits(probe.preprocess(image)))
    tiles = result.all_tiles                       # (x, y, kind, logit), regular first
    scores = [1 / (1 + np.exp(-v)) for *_, v in tiles]
    order = sorted(range(len(tiles)), key=lambda i: -scores[i])
    rank = {tile: position + 1 for position, tile in enumerate(order)}
    row = {
        "image": image_path.name, "width": image.width, "height": image.height,
        "tiles": result.n_patches, "edge_tiles": len(result.edge_logits), "padded": result.padded,
        "image_score": round(result.score, 6),
        "max_regular_score": round(max(result.tile_scores, default=0.0), 6),
        "max_local_score": round(result.max_local_score, 6),
        "max_local_kind": tiles[order[0]][2] if tiles else "",
        "time_regular_s": round(time_regular, 3), "time_all_s": round(time_all, 3),
        "extra_time_s": round(time_all - time_regular, 3),
        **{c: "" for c in COLUMNS if c.startswith("edit_")},
    }
    if mask_path is None:
        return row
    mask = load_mask(mask_path, image.size)
    inside = [int(mask[y:y + CROP, x:x + CROP].sum()) for x, y, _, _ in tiles]
    covered = probe.coverage_mask(*image.size, [(x, y, k) for x, y, k, _ in tiles])
    regular = probe.coverage_mask(*image.size, [(x, y, k) for x, y, k, _ in tiles if k == "regular"])
    edit_tiles = [i for i, n in enumerate(inside) if n]
    best = min(edit_tiles, key=lambda i: rank[i]) if edit_tiles else None
    row.update({
        "edit_px": int(mask.sum()), "edit_outside_upstream_px": int((mask & ~regular).sum()),
        "edit_uncovered_px": int((mask & ~covered).sum()), "edit_tiles": len(edit_tiles),
        "edit_tile_max_prob": "" if best is None else round(scores[best], 6),
        "edit_tile_best_rank": "" if best is None else f"{rank[best]}/{len(tiles)}",
        "edit_tile_best_kind": "" if best is None else tiles[best][2],
        "edit_tile_is_highest": "" if best is None else rank[best] == 1,
    })
    return row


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
    parser.add_argument("--masks", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--unmasked", action="store_true", help="also measure images without a mask")
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    parser.add_argument("--make-blind-strips", type=Path, metavar="OUT_DIR")
    parser.add_argument("--ai-source", type=Path)
    parser.add_argument("--ai-mask", type=Path)
    args = parser.parse_args(argv)
    if args.make_blind_strips:
        if not (args.ai_source and args.ai_mask):
            parser.error("--make-blind-strips needs --ai-source and --ai-mask")
        for path in make_blind_strips(args.images.expanduser(), args.ai_source.expanduser(),
                                      args.ai_mask.expanduser(), args.make_blind_strips.expanduser()):
            print(path)
        return 0
    if args.out is None or (args.masks is None and not args.unmasked):
        parser.error("measuring needs --out and --masks (or --unmasked)")
    runtime.go_offline()
    from forensics.probe import ProbeDetector

    detector = ProbeDetector(device=args.device, dtype="fp32")
    if not detector.available:
        print(f"PROBE unavailable: {detector.unavailable_reason}", file=sys.stderr)
        return 1
    rows = []
    masks = args.masks.expanduser() if args.masks else None
    for image, mask in pairs(args.images.expanduser(), masks, args.unmasked):
        rows.append(measure(detector, image, mask))
        print(",".join(str(rows[-1][c]) for c in COLUMNS), flush=True)
    write(rows, args.out.expanduser())
    print(f"{len(rows)} images measured -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
