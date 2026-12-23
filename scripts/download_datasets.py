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
import csv
import io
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
# Chosen once with --select-cf (rule in select_cf; 2026-12-23). Its output:
# 24 files, 4.84 GB, 3017 images (1005 real, 2012 AI), 21 generators: DFGAN, Dalle2, Dalle3, DeciDiffusionV2,
#   FLUX-dev, FLUX-schnell, Firefly_Image2, Firefly_Image3, GALIP, Hourglass, IdeogramV1, IdeogramV2, Imagen3,
#   LCM_lora_sdv15, LCM_lora_sdxl, LCM_lora_ssd1b, MidjourneyV5_2, MidjourneyV6_1, kandinsky_2_2,
#   kvikontent_midjourney_v6, stable_cascade
CF_FILES: tuple[tuple[str, int], ...] = (
    ("data/CompEval-00004-of-00413.parquet", 14_729_915),   # 125 AI, DFGAN
    ("data/CompEval-00008-of-00413.parquet", 13_455_088),   # 125 real, MidjourneyV6_1
    ("data/CompEval-00016-of-00413.parquet", 193_507_834),   # 125 AI, stable_cascade
    ("data/CompEval-00062-of-00413.parquet", 211_495_434),   # 125 AI, LCM_lora_sdxl
    ("data/CompEval-00107-of-00413.parquet", 173_642_142),   # 126 real, Hourglass
    ("data/CompEval-00126-of-00413.parquet", 128_469_757),   # 126 AI, GALIP/Hourglass
    ("data/CompEval-00131-of-00413.parquet", 9_870_082),   # 126 real, FLUX-dev
    ("data/CompEval-00143-of-00413.parquet", 111_543_244),   # 126 AI, FLUX-schnell/IdeogramV2
    ("data/CompEval-00174-of-00413.parquet", 175_343_096),   # 126 AI, Imagen3
    ("data/CompEval-00181-of-00413.parquet", 68_427_274),   # 126 AI, Firefly_Image2
    ("data/CompEval-00199-of-00413.parquet", 80_631_919),   # 125 real, Firefly_Image3/LCM_lora_ssd1b
    ("data/CompEval-00215-of-00413.parquet", 61_746_760),   # 126 AI, kvikontent_midjourney_v6
    ("data/CompEval-00222-of-00413.parquet", 2_277_585_306),   # 126 real, Dalle3/kvikontent_midjourney_v6
    ("data/CompEval-00227-of-00413.parquet", 211_554_209),   # 126 AI, Dalle3
    ("data/CompEval-00233-of-00413.parquet", 10_914_386),   # 126 real, IdeogramV2
    ("data/CompEval-00242-of-00413.parquet", 114_020_303),   # 126 AI, kandinsky_2_2
    ("data/CompEval-00248-of-00413.parquet", 209_023_164),   # 126 AI, Dalle2
    ("data/CompEval-00251-of-00413.parquet", 206_458_988),   # 126 AI, Dalle2
    ("data/CompEval-00252-of-00413.parquet", 210_404_685),   # 126 AI, Dalle2
    ("data/CompEval-00317-of-00413.parquet", 74_072_188),   # 126 AI, Dalle3/DeciDiffusionV2
    ("data/CompEval-00363-of-00413.parquet", 44_781_350),   # 126 AI, LCM_lora_sdv15
    ("data/CompEval-00369-of-00413.parquet", 14_821_096),   # 126 real, MidjourneyV5_2
    ("data/CompEval-00408-of-00413.parquet", 207_598_221),   # 125 AI, IdeogramV1
    ("data/CompEval-00412-of-00413.parquet", 15_725_746),   # 125 real, IdeogramV1
)


# Columns per schema: image bytes, label, generator.
COLUMNS = {
    "openfake": {"image": "image", "label": "label", "generator": "model"},
    "commfor": {"image": "image_data", "label": "label", "generator": "model_name", "format": "format"},
}
LABELS = {
    "openfake": {"real": "real", "fake": "ai"},
    "commfor": {0: "real", 1: "ai"},
}
EXTENSIONS = {"JPEG": "jpg", "PNG": "png", "WEBP": "webp", "GIF": "gif", "BMP": "bmp", "TIFF": "tif"}
LABEL_COLUMNS = ["benchmark", "file", "label", "label_raw", "generator", "source_parquet", "row"]
BATCH_ROWS = 64
NOTICE = ("Licences allow non-commercial use only: this data is for internal research and evaluation, "
          "never shared with customers or used in a product.")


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


class ExtractError(RuntimeError):
    """A row cannot be turned into an image with a known label; the run stops."""


def image_id(parquet: Path, row: int) -> str:
    return f"{parquet.stem}-{row:06d}"


def _extension(data: bytes, declared: str | None = None) -> str:
    fmt = declared
    if not fmt:
        from PIL import Image

        with Image.open(io.BytesIO(data)) as img:     # reads the header only
            fmt = img.format
    return EXTENSIONS.get(str(fmt).upper(), str(fmt).lower())


def _image_bytes(value) -> bytes:
    """OpenFake stores {"bytes", "path"} structs, CommunityForensics plain binary."""
    return value["bytes"] if isinstance(value, dict) else value


def extract(parquet: Path, benchmark: Benchmark, root: Path) -> tuple[int, int]:
    """Write each row's original image bytes to images/<benchmark>/<id>.<ext>; (rows, newly written)."""
    import pyarrow.parquet as pq

    cols = COLUMNS[benchmark.schema]
    wanted = [cols["image"]] + ([cols["format"]] if "format" in cols else [])
    out_dir = root / "images" / benchmark.key
    out_dir.mkdir(parents=True, exist_ok=True)
    existing = {p.stem for p in out_dir.iterdir()}
    rows = written = 0
    for batch in pq.ParquetFile(parquet).iter_batches(columns=wanted, batch_size=BATCH_ROWS):
        table = batch.to_pydict()
        for i, value in enumerate(table[cols["image"]]):
            row, rows = rows, rows + 1
            name = image_id(parquet, row)
            if name in existing:
                continue
            data = _image_bytes(value)
            if not data:
                raise ExtractError(f"{parquet.name} row {row}: no image bytes")
            declared = table[cols["format"]][i] if "format" in cols else None
            target = out_dir / f"{name}.{_extension(data, declared)}"
            partial = target.with_suffix(target.suffix + ".part")
            partial.write_bytes(data)
            partial.replace(target)            # never leave a half-written image behind
            written += 1
    return rows, written


def label_rows(parquet: Path, benchmark: Benchmark, root: Path) -> list[dict]:
    """labels.csv rows for one parquet file, from its label columns only (no image bytes read)."""
    import pyarrow.parquet as pq

    cols = COLUMNS[benchmark.schema]
    mapping = LABELS[benchmark.schema]
    files = {p.stem: p for p in (root / "images" / benchmark.key).glob(f"{parquet.stem}-*")}
    table = pq.read_table(parquet, columns=[cols["label"], cols["generator"]]).to_pydict()
    out = []
    for row, (raw, generator) in enumerate(zip(table[cols["label"]], table[cols["generator"]])):
        if raw not in mapping:
            raise ExtractError(f"{parquet.name} row {row}: unknown label {raw!r} (expected one of {list(mapping)})")
        image = files.get(image_id(parquet, row))
        out.append({"benchmark": benchmark.key,
                    "file": image.relative_to(root).as_posix() if image else "",
                    "label": mapping[raw], "label_raw": raw, "generator": generator,
                    "source_parquet": parquet.relative_to(root).as_posix(), "row": row})
    return out


def write_labels(root: Path, log=print) -> list[dict]:
    """Rebuild labels.csv from every benchmark parquet file present under root, in ORDER."""
    rows = []
    for f in files():
        path = f.local(root)
        if path.exists():
            rows += label_rows(path, f.benchmark, root)
    with (root / "labels.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=LABEL_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    log(f"labels.csv: {len(rows)} rows")
    return rows


def summary(root: Path, rows: list[dict]) -> str:
    """Per benchmark: files, images, real, AI and bytes; totals; licences and the use notice."""
    lines = [f"{'Benchmark':<20} {'files':>5} {'images':>7} {'real':>7} {'AI':>7} {'size':>10}"]
    totals = [0, 0, 0, 0, 0]
    for key in ORDER:
        present = [f for f in files(key) if f.local(root).exists()]
        if not present:
            continue
        mine = [r for r in rows if r["benchmark"] == key]
        real = sum(r["label"] == "real" for r in mine)
        counts = [len(present), len(mine), real, len(mine) - real, sum(f.size for f in present)]
        totals = [a + b for a, b in zip(totals, counts)]
        lines.append(f"{BENCHMARKS[key].name:<20} {counts[0]:>5} {counts[1]:>7} {counts[2]:>7} {counts[3]:>7} "
                     f"{_gb(counts[4]):>10}")
    lines.append(f"{'Total':<20} {totals[0]:>5} {totals[1]:>7} {totals[2]:>7} {totals[3]:>7} {_gb(totals[4]):>10}")
    lines += [f"{b.name}: {b.repo_id} ({b.licence})" for b in BENCHMARKS.values()]
    lines.append(NOTICE)
    return "\n".join(lines)


def run(root: Path, selected: list[RemoteFile], downloader: Callable[..., str] = hf_download,
        extract_images: bool = True, log=print) -> dict[str, list[Path]]:
    """Per benchmark in ORDER: download all of its files, then extract them; finally rebuild labels.csv."""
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
        if extract_images:
            for path in paths:
                rows, written = extract(path, BENCHMARKS[key], root)
                log(f"  extracted {path.name}: {rows} images, {written} new")
    if extract_images and done:
        log(summary(root, write_labels(root, log)))
    return done


# --- CommunityForensics file selection (--select-cf) ------------------------

CF_COUNT = 24
CF_REAL_SHARE = 1 / 3            # 8 real files and 16 AI files
CF_LARGE_REAL = 1                # of which 1 file of high-resolution camera photos (>= 1 GB)
CF_LARGE_BYTES = 1e9
CF_TARGET_BYTES = (4e9, 6e9)


def _file_number(path: str) -> int:
    return int(Path(path).stem.split("-")[1])


def _pick(group: list[dict], want: int, covered: set[str]) -> list[dict]:
    """`want` files from `group` (already in preference order), new generators first."""
    picked: list[dict] = []
    for new_only in (True, False):
        for f in group:
            if len(picked) == want:
                break
            if f in picked or (new_only and set(f["generators"]) <= covered):
                continue
            picked.append(f)
            covered |= set(f["generators"])
    if len(picked) < want:
        raise ValueError(f"only {len(picked)} of {want} files available")
    return picked


def select_cf(footers: list[dict], n: int = CF_COUNT, target: tuple[float, float] = CF_TARGET_BYTES) -> list[dict]:
    """The rule behind CF_FILES, applied to parquet footers (path, size, label_min/max, generators).

    - Only files with a single label are used: real (label max 0) and AI (label min 1).
    - n/3 real files and the rest AI, so about a third of the images are real.
    - The other files come first: those whose size is closest to (middle of target) / n.
      Ties go by file number. A file with a generator not yet chosen beats one without,
      so the selection covers as many generators as possible.
    - Then one real file is a large one (>= 1 GB: high-resolution camera photos): the one
      that brings the total closest to the middle of target (new generators first).
    - The total must fall inside `target`, else the rule fails loudly.

    Decided in the tracker (benchmark-datasets, q1 = a): without the large real file the
    selection is only about 2.7 GB, because AI files are at most about 220 MB.
    """
    each = sum(target) / 2 / n
    by_fit = sorted(footers, key=lambda f: (abs(f["size"] - each), _file_number(f["path"])))
    real = [f for f in by_fit if f["label_max"] == 0 and f["size"] < CF_LARGE_BYTES]
    ai = [f for f in by_fit if f["label_min"] == 1]
    n_real = round(n * CF_REAL_SHARE)
    covered: set[str] = set()
    chosen = _pick(real, n_real - CF_LARGE_REAL, covered)
    chosen += _pick(ai, n - n_real, covered)
    rest = sum(target) / 2 - sum(f["size"] for f in chosen)
    large_real = sorted((f for f in footers if f["label_max"] == 0 and f["size"] >= CF_LARGE_BYTES),
                        key=lambda f: (abs(f["size"] - rest), _file_number(f["path"])))
    chosen += _pick(large_real, CF_LARGE_REAL, covered)
    total = sum(f["size"] for f in chosen)
    if not target[0] <= total <= target[1]:
        raise ValueError(f"selection is {_gb(total)}, outside {_gb(int(target[0]))}-{_gb(int(target[1]))}")
    return sorted(chosen, key=lambda f: _file_number(f["path"]))


def read_cf_footers(workers: int = 8) -> list[dict]:
    """Footer facts for every CompEval file at the pinned revision; reads metadata only, no image data."""
    from concurrent.futures import ThreadPoolExecutor

    os.environ["HF_HUB_OFFLINE"] = "0"
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    base = f"datasets/{COMMFOR}@{COMMFOR_REVISION}/data"
    entries = sorted((e for e in fs.ls(base, detail=True) if e["name"].endswith(".parquet")),
                     key=lambda e: e["name"])

    def footer(entry: dict) -> dict:
        with fs.open(entry["name"], "rb", block_size=1 << 16) as fh:
            meta = pq.ParquetFile(fh).metadata
        names = [meta.schema.column(i).name for i in range(meta.num_columns)]
        labels, generators = [], set()
        for g in range(meta.num_row_groups):
            group = meta.row_group(g)
            stats = group.column(names.index("label")).statistics
            labels += [stats.min, stats.max]
            gen = group.column(names.index("model_name")).statistics
            generators |= {gen.min, gen.max}
        return {"path": "data/" + entry["name"].rsplit("/", 1)[1], "size": entry["size"], "rows": meta.num_rows,
                "label_min": min(labels), "label_max": max(labels), "generators": sorted(generators)}

    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(footer, entries))


def print_cf_selection(chosen: list[dict], out=sys.stdout) -> None:
    rows = sum(f["rows"] for f in chosen)
    real = sum(f["rows"] for f in chosen if f["label_max"] == 0)
    generators = sorted({g for f in chosen for g in f["generators"]})
    print(f"# {len(chosen)} files, {_gb(sum(f['size'] for f in chosen))}, {rows} images "
          f"({real} real, {rows - real} AI), {len(generators)} generators: {', '.join(generators)}", file=out)
    print("CF_FILES = (", file=out)
    for f in chosen:
        print(f'    ("{f["path"]}", {f["size"]:_}),   # {f["rows"]} {"real" if f["label_max"] == 0 else "AI"}, '
              f'{"/".join(f["generators"])}', file=out)
    print(")", file=out)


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
    if args.select_cf:
        print_cf_selection(select_cf(read_cf_footers()))
        return 0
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
