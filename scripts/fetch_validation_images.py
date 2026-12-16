"""Download the public validation images listed in validation_sources.csv.

    python scripts/fetch_validation_images.py [--target ~/claim-forensics-data/public]

real/  : CC-licensed photographs from Wikimedia Commons (SHA-1 verified against
         the hash Commons publishes; attribution written to ATTRIBUTION.csv).
fake/  : the AI-generated upstream examples from third_party/dinolizer/image_examples.

Images are stored outside the repository. Downloading them does not run any
model; running the models on them still needs the licence gate.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import shutil
import sys
import time
import urllib.error
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from forensics import REPO_ROOT  # noqa: E402
from forensics.upstream import DINOLIZER, checkout_dir  # noqa: E402
from setup_models import download  # noqa: E402

SOURCES = REPO_ROOT / "validation_sources.csv"
DEFAULT_TARGET = Path.home() / "claim-forensics-data" / "public"
ALLOWED_LICENCES = ("CC0", "CC BY ", "Public domain")
PAUSE_S = 2.0
RETRIES = 3


def sha1_file(path: Path) -> str:
    digest = hashlib.sha1()
    with path.open("rb") as fh:
        while block := fh.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def read_sources(path: Path = SOURCES) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    for row in rows:
        if not row["licence"].startswith(ALLOWED_LICENCES):
            raise ValueError(f"{row['filename']}: licence {row['licence']} is not CC0/CC BY/public domain")
        if not row["url"].startswith("https://"):
            raise ValueError(f"{row['filename']}: non-HTTPS URL")
        if "/" in row["filename"] or row["filename"].startswith("."):
            raise ValueError(f"unsafe filename: {row['filename']}")
    return rows


def download_politely(url: str, path: Path, sleep=time.sleep) -> None:
    """Download with retries on HTTP 429, honouring Retry-After (capped at 60 s)."""
    for attempt in range(RETRIES + 1):
        try:
            download(url, path)
            return
        except urllib.error.HTTPError as exc:
            if exc.code != 429 or attempt == RETRIES:
                raise
            retry_after = exc.headers.get("Retry-After") if exc.headers else None
            wait = min(60.0, float(retry_after)) if retry_after and retry_after.isdigit() else 10.0 * (attempt + 1)
            print(f"rate limited; retrying {path.name} in {wait:.0f}s")
            sleep(wait)


def fetch(rows: list[dict], target: Path, sleep=time.sleep) -> list[str]:
    problems = []
    for index, row in enumerate(rows):
        path = target / row["folder"] / row["filename"]
        if path.exists() and sha1_file(path) == row["sha1"]:
            print(f"ok (cached) {path.name}")
            continue
        if index:
            sleep(PAUSE_S)
        try:
            download_politely(row["url"], path, sleep)
        except OSError as exc:
            problems.append(f"{row['filename']}: {exc}")
            continue
        if sha1_file(path) != row["sha1"]:
            path.unlink()
            problems.append(f"{row['filename']}: SHA-1 mismatch")
        else:
            print(f"downloaded {path.name} ({row['licence']}, {row['author']})")
    return problems


def write_attribution(rows: list[dict], target: Path) -> None:
    with (target / "ATTRIBUTION.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["folder", "filename", "author", "licence", "licence_url", "source_page"],
                                extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def copy_upstream_examples(target: Path) -> int:
    source = checkout_dir(DINOLIZER) / "image_examples"
    if not source.is_dir():
        print("third_party/dinolizer not cloned; run ./install.sh to add the AI-generated examples")
        return 0
    (target / "fake").mkdir(parents=True, exist_ok=True)
    count = 0
    for path in sorted(source.iterdir()):
        if path.suffix.lower() in (".png", ".jpg", ".jpeg"):
            shutil.copy2(path, target / "fake" / path.name)
            count += 1
    return count


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--target", type=Path, default=DEFAULT_TARGET)
    args = parser.parse_args(argv)
    target = args.target.expanduser().resolve()
    if REPO_ROOT.resolve() in (target, *target.parents):
        print("Refusing to store images inside the repository.")
        return 2
    rows = read_sources()
    problems = fetch(rows, target)
    write_attribution(rows, target)
    print(f"copied {copy_upstream_examples(target)} upstream AI-generated examples to {target / 'fake'}")
    for problem in problems:
        print(f"FAILED {problem}")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
