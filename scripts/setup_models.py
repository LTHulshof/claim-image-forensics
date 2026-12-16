"""One-time setup: clone the pinned upstream repositories and download the weights.

    python scripts/setup_models.py --code-only   # clone upstream code only (no licence gate)
    python scripts/setup_models.py               # also download weights (needs licence gate)
    python scripts/setup_models.py --verify      # re-check every file against models/manifest.json

All downloads use HTTPS. Published SHA-256 hashes are checked where the host
provides them; otherwise the hash is recorded on first download and verified
on every later load.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from forensics import MODELS_DIR, THIRD_PARTY_DIR  # noqa: E402
from forensics.checkpoints import (  # noqa: E402
    IntegrityError,
    load_manifest,
    save_manifest,
    sha256_file,
    verify_all,
    verify_file,
)
from forensics.gates import MODEL_LICENCE, GateClosed, require  # noqa: E402


@dataclass(frozen=True)
class Upstream:
    name: str
    url: str
    commit: str


UPSTREAMS = (
    Upstream("PROBE-AIGI-Detection", "https://github.com/Amamiya-C/PROBE-AIGI-Detection.git",
             "b415faeb5c985e92ab182445c429de8cb53f068f"),
    Upstream("dinolizer", "https://github.com/anonyme610/dinolizer.git",
             "3241ce530a685e6e0560db4e0d8aaa9f28de6fc6"),
)


@dataclass(frozen=True)
class WeightFile:
    rel: str            # path below models/
    url: str
    size: int | None
    sha256: str | None  # published hash, or None (recorded on first download)
    source: str


PROBE_REVISION = "423e5877bc5ac51248508de56f3ac22f7dd1128f"
BACKBONE_REVISION = "e4c89a4e05589de9b3e188688a303d0f3c04d0f3"
BACKBONE_URL = f"https://huggingface.co/facebook/dinov2-with-registers-large/resolve/{BACKBONE_REVISION}"

WEIGHTS = (
    WeightFile(
        "probe/DINOv2_best_model_step_34999.pth",
        "https://modelscope.cn/models/shuinishaojiu/PROBE-AIGI-Detection/resolve/"
        f"{PROBE_REVISION}/DINOv2_best_model_step_34999.pth",
        1217679947, "c8caa9bad54c029e4d22e1909c4673e46a239d8419a986e0ab461d423a450156",
        "ModelScope (published SHA-256)"),
    WeightFile("dinov2-with-registers-large/model.safetensors", f"{BACKBONE_URL}/model.safetensors",
               1217539376, "edccedab2c4e164e80833096de89a32a6e8d7365870499a066a61dbc8894b42b",
               "Hugging Face LFS (published SHA-256)"),
    WeightFile("dinov2-with-registers-large/config.json", f"{BACKBONE_URL}/config.json",
               1003, None, "Hugging Face (pinned revision)"),
    WeightFile("dinov2-with-registers-large/preprocessor_config.json",
               f"{BACKBONE_URL}/preprocessor_config.json", 436, None, "Hugging Face (pinned revision)"),
)

DINOLIZER_ZIP = WeightFile("dinolizer/weights.zip",
                           "https://nextcloud.univ-lille.fr/index.php/s/HS6CLT73DZpZEyq/download",
                           None, None, "Université de Lille Nextcloud (no published hash)")


# --- upstream code -----------------------------------------------------------

def clone_upstream(upstream: Upstream, third_party: Path = THIRD_PARTY_DIR) -> Path:
    target = third_party / upstream.name
    if not target.exists():
        third_party.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--quiet", upstream.url, str(target)], check=True)
    subprocess.run(["git", "-C", str(target), "checkout", "--quiet", upstream.commit], check=True)
    head = subprocess.run(["git", "-C", str(target), "rev-parse", "HEAD"],
                          check=True, capture_output=True, text=True).stdout.strip()
    if head != upstream.commit:
        raise IntegrityError(f"{upstream.name} is at {head}, expected {upstream.commit}")
    return target


# --- downloads -----------------------------------------------------------------

def download(url: str, target: Path, expected_size: int | None = None, chunk: int = 1 << 20) -> None:
    """HTTPS download with resume via a .part file and HTTP Range."""
    if not url.startswith("https://"):
        raise ValueError(f"refusing non-HTTPS URL: {url}")
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    offset = part.stat().st_size if part.exists() else 0
    if expected_size is not None and offset > expected_size:
        part.unlink()
        offset = 0
    request = urllib.request.Request(url, headers={"User-Agent": "claim-image-forensics-setup"})
    if offset:
        request.add_header("Range", f"bytes={offset}-")
    with urllib.request.urlopen(request, timeout=60) as response:
        if offset and response.status != 206:
            offset = 0  # server ignored Range: start over
        with part.open("ab" if offset else "wb") as fh:
            total = offset
            while block := response.read(chunk):
                fh.write(block)
                total += len(block)
                if expected_size:
                    print(f"\r  {target.name}: {total / expected_size:6.1%}", end="", flush=True)
    if expected_size:
        print()
    part.replace(target)


def fetch_weight(weight: WeightFile, models_dir: Path, manifest: dict[str, dict]) -> None:
    target = models_dir / weight.rel
    entry = manifest.get(weight.rel)
    if target.exists() and entry:
        verify_file(target, entry)
        print(f"  ok (cached): {weight.rel}")
        return
    print(f"  downloading {weight.rel} from {weight.source}")
    download(weight.url, target, weight.size)
    actual_sha = sha256_file(target)
    actual_size = target.stat().st_size
    if weight.size is not None and actual_size != weight.size:
        target.unlink()
        raise IntegrityError(f"{weight.rel}: size {actual_size} != published {weight.size}")
    if weight.sha256 is not None and actual_sha != weight.sha256:
        target.unlink()
        raise IntegrityError(f"{weight.rel}: SHA-256 {actual_sha} != published {weight.sha256}")
    manifest[weight.rel] = {
        "url": weight.url, "size": actual_size, "sha256": actual_sha,
        "sha256_source": "published" if weight.sha256 else "recorded at first download",
        "source": weight.source,
    }


def safe_extract(archive: Path, destination: Path) -> list[Path]:
    """Extract a zip, refusing absolute paths, '..' components and symlinks."""
    destination = destination.resolve()
    extracted = []
    with zipfile.ZipFile(archive) as zf:
        for info in zf.infolist():
            name = Path(info.filename)
            if name.is_absolute() or ".." in name.parts:
                raise IntegrityError(f"unsafe path in archive: {info.filename}")
            if (info.external_attr >> 16) & 0o170000 == 0o120000:
                raise IntegrityError(f"symlink in archive: {info.filename}")
            target = (destination / name).resolve()
            if destination not in target.parents and target != destination:
                raise IntegrityError(f"unsafe path in archive: {info.filename}")
        for info in zf.infolist():
            if info.is_dir():
                continue
            target = destination / info.filename
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            extracted.append(target)
    return extracted


def fetch_dinolizer(models_dir: Path, manifest: dict[str, dict]) -> None:
    fetch_weight(DINOLIZER_ZIP, models_dir, manifest)
    extract_dir = models_dir / "dinolizer" / "extracted"
    if not extract_dir.exists():
        for path in safe_extract(models_dir / DINOLIZER_ZIP.rel, extract_dir):
            rel = path.relative_to(models_dir).as_posix()
            manifest[rel] = {"size": path.stat().st_size, "sha256": sha256_file(path),
                             "sha256_source": "recorded at extraction", "source": DINOLIZER_ZIP.rel}


def download_weights(models_dir: Path = MODELS_DIR) -> list[str]:
    """Download all weights; return a list of problems (empty if everything is ok)."""
    require(MODEL_LICENCE)
    manifest = load_manifest(models_dir)
    problems = []
    for weight in WEIGHTS:
        try:
            fetch_weight(weight, models_dir, manifest)
        except (OSError, IntegrityError) as exc:
            problems.append(f"{weight.rel}: {exc}")
        save_manifest(manifest, models_dir)
    try:
        fetch_dinolizer(models_dir, manifest)
    except (OSError, IntegrityError, zipfile.BadZipFile) as exc:
        problems.append(f"DinoLizer weights: {exc}")
    save_manifest(manifest, models_dir)
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--code-only", action="store_true", help="only clone the pinned upstream repositories")
    parser.add_argument("--verify", action="store_true", help="verify every file in models/manifest.json")
    args = parser.parse_args(argv)

    if args.verify:
        results = verify_all()
        if not results:
            print("No manifest: no weights downloaded yet.")
            return 1
        for rel, error in sorted(results.items()):
            print(f"{'FAIL' if error else 'ok  '} {rel}{'  ' + error if error else ''}")
        return 1 if any(results.values()) else 0

    for upstream in UPSTREAMS:
        print(f"upstream {upstream.name} @ {upstream.commit[:7]}: {clone_upstream(upstream)}")
    if args.code_only:
        return 0

    try:
        problems = download_weights()
    except GateClosed as exc:
        print(f"Weights not downloaded: {exc}")
        return 2
    for problem in problems:
        print(f"MISSING {problem}")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
