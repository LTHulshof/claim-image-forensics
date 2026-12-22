"""Pinned upstream repositories in third_party/ (gitignored, never vendored)."""
from __future__ import annotations

import functools
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from forensics import THIRD_PARTY_DIR


@dataclass(frozen=True)
class Upstream:
    name: str
    url: str
    commit: str
    import_root: str = ""  # sub-directory to put on sys.path


PROBE = Upstream("PROBE-AIGI-Detection", "https://github.com/Amamiya-C/PROBE-AIGI-Detection.git",
                 "b415faeb5c985e92ab182445c429de8cb53f068f", "inference")
DINOLIZER = Upstream("dinolizer", "https://github.com/anonyme610/dinolizer.git",
                     "3241ce530a685e6e0560db4e0d8aaa9f28de6fc6")
UPSTREAMS = (PROBE, DINOLIZER)


class UpstreamMissing(RuntimeError):
    """The pinned upstream checkout is absent or at the wrong commit."""


def checkout_dir(upstream: Upstream, third_party: Path = THIRD_PARTY_DIR) -> Path:
    return third_party / upstream.name


@functools.cache
def ensure_on_path(upstream: Upstream, third_party: Path = THIRD_PARTY_DIR) -> Path:
    """Verify the pinned checkout and put its import root on sys.path."""
    root = checkout_dir(upstream, third_party)
    if not root.is_dir():
        raise UpstreamMissing(f"{upstream.name} not found in {third_party}; run ./install.sh")
    head = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"],
                          capture_output=True, text=True).stdout.strip()
    if head != upstream.commit:
        raise UpstreamMissing(f"{upstream.name} is at {head or 'unknown'}, expected {upstream.commit}")
    import_root = root / upstream.import_root if upstream.import_root else root
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))
    return import_root
