"""Scan a dataset directory: original/ synthetic/ edited/ benign/ [masks/] [labels.csv]."""
from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

CATEGORIES = ("original", "synthetic", "edited", "benign")
GENUINE = ("original", "benign")
AI = ("synthetic", "edited")
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")
MASK_SUFFIXES = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


@dataclass
class Entry:
    path: Path
    category: str
    manipulation_type: str
    mask_path: Path | None = None

    @property
    def label(self) -> int:
        return 1 if self.category in AI else 0


@dataclass
class Scan:
    root: Path
    entries: list[Entry] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def _images(folder: Path, suffixes=IMAGE_SUFFIXES) -> list[Path]:
    return sorted(p for p in folder.iterdir()
                  if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in suffixes)


def read_labels(path: Path) -> dict[str, str]:
    """labels.csv: filename,manipulation_type. Filename may be 'edited/x.jpg' or 'x.jpg'."""
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames or not {"filename", "manipulation_type"} <= set(reader.fieldnames):
            raise ValueError("labels.csv needs the columns: filename, manipulation_type")
        return {row["filename"].strip(): row["manipulation_type"].strip()
                for row in reader if row.get("filename") and row.get("manipulation_type")}


def scan(root: Path) -> Scan:
    root = Path(root).expanduser()
    if not root.is_dir():
        raise FileNotFoundError(f"dataset directory not found: {root}")
    result = Scan(root)
    labels = read_labels(root / "labels.csv") if (root / "labels.csv").exists() else {}
    masks_dir = root / "masks"
    masks = {p.stem: p for p in _images(masks_dir, MASK_SUFFIXES)} if masks_dir.is_dir() else {}
    if not masks_dir.is_dir():
        result.missing.append("masks")
    for category in CATEGORIES:
        folder = root / category
        if not folder.is_dir():
            result.missing.append(category)
            continue
        for path in _images(folder):
            rel = f"{category}/{path.name}"
            mtype = labels.get(rel) or labels.get(path.name) or category
            mask = masks.get(path.stem) if category == "edited" else None
            result.entries.append(Entry(path, category, mtype, mask))
    edited = [e for e in result.entries if e.category == "edited"]
    without = [e.path.name for e in edited if e.mask_path is None]
    if edited and without:
        result.notes.append(f"{len(without)} of {len(edited)} edited images have no mask")
    return result
