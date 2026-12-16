"""Checkpoint integrity verification and safe loading.

Every load verifies size and SHA-256 against models/manifest.json first, then
uses torch.load(weights_only=True). Extra pickled types must be allow-listed
explicitly; weights_only=False is never used.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

from forensics import MODELS_DIR


class IntegrityError(RuntimeError):
    """A file is missing or does not match its manifest entry."""


def manifest_path(models_dir: Path = MODELS_DIR) -> Path:
    return models_dir / "manifest.json"


def load_manifest(models_dir: Path = MODELS_DIR) -> dict[str, dict]:
    path = manifest_path(models_dir)
    if not path.exists():
        return {}
    return json.loads(path.read_text())


def save_manifest(manifest: dict[str, dict], models_dir: Path = MODELS_DIR) -> None:
    models_dir.mkdir(parents=True, exist_ok=True)
    manifest_path(models_dir).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def verify_file(path: Path, entry: dict) -> None:
    """Raise IntegrityError unless path exists with the expected size and SHA-256."""
    if not path.is_file():
        raise IntegrityError(f"missing: {path}")
    size = path.stat().st_size
    if "size" in entry and size != entry["size"]:
        raise IntegrityError(f"size mismatch for {path.name}: {size} != {entry['size']}")
    actual = sha256_file(path)
    if actual != entry.get("sha256"):
        raise IntegrityError(f"SHA-256 mismatch for {path.name}: {actual} != {entry.get('sha256')}")


def verify_all(models_dir: Path = MODELS_DIR) -> dict[str, str | None]:
    """Return {relative path: None if ok else error message} for every manifest entry."""
    results: dict[str, str | None] = {}
    for rel, entry in load_manifest(models_dir).items():
        try:
            verify_file(models_dir / rel, entry)
            results[rel] = None
        except IntegrityError as exc:
            results[rel] = str(exc)
    return results


def safe_torch_load(path: Path, models_dir: Path = MODELS_DIR, allowed_globals: Iterable[Any] = ()) -> Any:
    """Verify path against the manifest, then load it with weights_only=True."""
    import torch

    rel = path.resolve().relative_to(models_dir.resolve()).as_posix()
    entry = load_manifest(models_dir).get(rel)
    if entry is None:
        raise IntegrityError(f"no manifest entry for {rel}; run scripts/setup_models.py")
    verify_file(path, entry)
    with torch.serialization.safe_globals(list(allowed_globals)):
        return torch.load(path, map_location="cpu", weights_only=True)
