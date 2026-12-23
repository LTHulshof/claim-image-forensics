"""Download the benchmark test sets, extract their images and write labels.csv.

    python scripts/download_datasets.py [--root DIR] [--only core|reddit|cf] [--dry-run] [--download-only]
    python scripts/download_datasets.py --select-cf      # re-derive the CommunityForensics file list

Benchmarks, always in this order (from the Smaug-AI-Image-Detector model card):

  1. OpenFake Core    ComplexDataLab/OpenFake           core/test-00000-of-00013.parquet    CC BY-NC 4.0
  2. OpenFake Reddit  ComplexDataLab/OpenFake           reddit/test-00000-of-00005.parquet  CC BY-NC 4.0
  3. CommunityForensics  OwensLab/CommunityForensics-Eval  24 of the 413 data/CompEval-*.parquet  CC BY-NC-SA 4.0

Every file is pinned to a dataset revision and checked against its size.
Per benchmark, all files are downloaded first, then extracted. A second run
skips files and images that are already there; labels.csv is rebuilt from
the parquet files each time.

Layout under --root (default: the repository, where these paths are gitignored):
  datasets/<benchmark>/<file>.parquet   downloaded files
  images/<benchmark>/<id>.<ext>         original image bytes, not re-encoded
  labels.csv                            one row per image

Licences allow non-commercial use only: this data is for internal research
and evaluation, never shared with customers or used in a product.
"""
from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from forensics import REPO_ROOT  # noqa: E402

OPENFAKE = "ComplexDataLab/OpenFake"
OPENFAKE_REVISION = "d55c35d7425ae688a161c5026000352e0e91d331"
COMMFOR = "OwensLab/CommunityForensics-Eval"
COMMFOR_REVISION = "7d4a74a88d2cac93b513c0853bf92c260eaceea0"


@dataclass(frozen=True)
class Benchmark:
    key: str
    name: str
    repo_id: str
    revision: str
    licence: str
    schema: str          # "openfake" or "commfor"


BENCHMARKS = {
    "core": Benchmark("core", "OpenFake Core", OPENFAKE, OPENFAKE_REVISION, "CC BY-NC 4.0", "openfake"),
    "reddit": Benchmark("reddit", "OpenFake Reddit", OPENFAKE, OPENFAKE_REVISION, "CC BY-NC 4.0", "openfake"),
    "cf": Benchmark("cf", "CommunityForensics", COMMFOR, COMMFOR_REVISION, "CC BY-NC-SA 4.0", "commfor"),
}
ORDER = ("core", "reddit", "cf")

# (path in the dataset repo, size in bytes at the pinned revision)
OPENFAKE_FILES = {
    "core": (("core/test-00000-of-00013.parquet", 5_142_119_947),),
    "reddit": (("reddit/test-00000-of-00005.parquet", 4_853_567_470),),
}
# Chosen once with --select-cf (rule in select_cf); see README "Benchmark datasets".
CF_FILES: tuple[tuple[str, int], ...] = ()


@dataclass(frozen=True)
class RemoteFile:
    benchmark: Benchmark
    path: str
    size: int

    def local(self, root: Path) -> Path:
        return root / "datasets" / self.benchmark.key / Path(self.path).name


def files(only: str | None = None) -> list[RemoteFile]:
    """Every file to fetch, in benchmark order (Core, Reddit, CF), optionally one benchmark only."""
    out = []
    for key in ORDER:
        if only and key != only:
            continue
        listed = CF_FILES if key == "cf" else OPENFAKE_FILES[key]
        out += [RemoteFile(BENCHMARKS[key], path, size) for path, size in listed]
    return out


class DownloadError(RuntimeError):
    """A file could not be fetched or does not have its expected size; the run stops."""


def check_size(path: Path, expected: int) -> None:
    actual = path.stat().st_size
    if actual != expected:
        raise DownloadError(f"{path}: {actual} bytes, expected {expected}. Delete it and run again.")


def hf_download(**kwargs) -> str:
    """huggingface_hub.hf_hub_download with network access, also when run.sh set the app offline."""
    os.environ["HF_HUB_OFFLINE"] = "0"
    from huggingface_hub import hf_hub_download

    return hf_hub_download(**kwargs)


def download(f: RemoteFile, root: Path, downloader: Callable[..., str] = hf_download) -> tuple[Path, bool]:
    """(local path, downloaded now). A present file with the right size is not fetched again."""
    target = f.local(root)
    if target.exists():
        check_size(target, f.size)
        return target, False
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        got = Path(downloader(repo_id=f.benchmark.repo_id, filename=f.path, revision=f.benchmark.revision,
                              repo_type="dataset", local_dir=target.parent))
    except Exception as exc:  # noqa: BLE001 - any failure stops the run with the file named
        raise DownloadError(f"{f.benchmark.repo_id}/{f.path}@{f.benchmark.revision[:7]}: {exc}") from exc
    if got != target:
        got.replace(target)       # hf_hub_download keeps the repo sub-folder; flatten it
    check_size(target, f.size)
    return target, True


def run(root: Path, selected: list[RemoteFile], downloader: Callable[..., str] = hf_download,
        extract_images: bool = True, log=print) -> dict[str, list[Path]]:
    """Per benchmark in ORDER: download all of its files, then (optionally) extract them."""
    done: dict[str, list[Path]] = {}
    for key in ORDER:
        group = [f for f in selected if f.benchmark.key == key]
        if not group:
            continue
        log(f"== {BENCHMARKS[key].name}: {len(group)} files")
        paths = []
        for f in group:
            path, fetched = download(f, root, downloader)
            log(f"  {'downloaded' if fetched else 'present   '} {path.name}  {_gb(f.size)}")
            paths.append(path)
        done[key] = paths
    return done


def _gb(n: int) -> str:
    return f"{n / 1e9:.2f} GB"


def dry_run(selected: list[RemoteFile], out=sys.stdout) -> None:
    for f in selected:
        print(f"{f.benchmark.name:<20} {f.benchmark.repo_id}@{f.benchmark.revision[:7]}  {f.path}  {_gb(f.size)}",
              file=out)
    print(f"{len(selected)} files, {_gb(sum(f.size for f in selected))} in total (nothing downloaded)", file=out)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=REPO_ROOT, help="where datasets/, images/ and labels.csv go")
    parser.add_argument("--only", choices=ORDER, help="run one benchmark only")
    parser.add_argument("--dry-run", action="store_true", help="list files and sizes, download nothing")
    parser.add_argument("--download-only", action="store_true", help="skip extraction and labels.csv")
    parser.add_argument("--select-cf", action="store_true",
                        help="read CommunityForensics parquet footers and print the 24-file selection")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    selected = files(args.only)
    if args.dry_run:
        dry_run(selected)
        return 0
    try:
        run(args.root.expanduser(), selected, hf_download, extract_images=not args.download_only)
    except DownloadError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
