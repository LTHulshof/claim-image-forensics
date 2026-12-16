"""Device selection, offline environment, precision policy and memory probing."""
from __future__ import annotations

import json
import logging
import os
import resource
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from forensics import MODELS_DIR

log = logging.getLogger(__name__)

OFFLINE_ENV = {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "HF_DATASETS_OFFLINE": "1",
    "PYTORCH_ENABLE_MPS_FALLBACK": "1",
    "NO_ALBUMENTATIONS_UPDATE": "1",  # albumentations checks PyPI for updates on import otherwise
}

FP16_VALIDATION_FILE = "fp16_validation.json"


def go_offline() -> None:
    """Force offline/no-telemetry settings. Call before importing transformers or timm."""
    already_offline = all(os.environ.get(k) == v for k, v in OFFLINE_ENV.items())
    os.environ.update(OFFLINE_ENV)
    if already_offline:
        return
    for module in ("transformers", "timm", "huggingface_hub"):
        if module in sys.modules:
            log.warning("%s was imported before go_offline(); offline mode set anyway", module)


def select_device(preferred: str | None = None) -> str:
    """Return 'mps' when available, else 'cpu'. FORENSICS_DEVICE or preferred overrides."""
    import torch

    preferred = (preferred or os.environ.get("FORENSICS_DEVICE") or "auto").lower()
    if preferred not in ("auto", "mps", "cpu"):
        raise ValueError(f"unknown device '{preferred}'; use auto, mps or cpu")
    mps_ok = torch.backends.mps.is_available()
    if preferred == "cpu":
        return "cpu"
    if preferred == "mps" and not mps_ok:
        log.warning("MPS requested but not available; falling back to CPU")
        return "cpu"
    return "mps" if mps_ok else "cpu"


@dataclass(frozen=True)
class DtypeDecision:
    name: str     # "fp32" or "fp16"
    reason: str

    @property
    def torch_dtype(self):
        import torch

        return torch.float16 if self.name == "fp16" else torch.float32


def fp16_validation_ok(model_key: str, checksums: dict[str, str], models_dir: Path = MODELS_DIR) -> tuple[bool, str]:
    """FP16 is allowed only if a passed validation exists for these exact checkpoints."""
    path = models_dir / FP16_VALIDATION_FILE
    if not path.exists():
        return False, "no FP16 validation has been run"
    report = json.loads(path.read_text()).get(model_key)
    if not report:
        return False, f"no FP16 validation for {model_key}"
    if not report.get("passed"):
        return False, f"FP16 validation failed for {model_key}"
    if report.get("checksums") != checksums:
        return False, "FP16 validation was run on different checkpoints"
    if report.get("n_images", 0) < 8:
        return False, "FP16 validation used fewer than 8 reference images"
    return True, f"FP16 validated on {report['n_images']} images ({report.get('date', '?')})"


def resolve_dtype(requested: str, model_key: str, checksums: dict[str, str],
                  models_dir: Path = MODELS_DIR) -> DtypeDecision:
    if requested == "fp32":
        return DtypeDecision("fp32", "default")
    if requested != "fp16":
        raise ValueError("dtype must be fp32 or fp16")
    ok, why = fp16_validation_ok(model_key, checksums, models_dir)
    return DtypeDecision("fp16", why) if ok else DtypeDecision("fp32", f"FP16 refused: {why}")


def _rss_peak_mb() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (1024 * 1024) if sys.platform == "darwin" else peak / 1024  # bytes on macOS, KiB on Linux


class MemoryProbe:
    """Peak memory during a block.

    MPS: the maximum of torch.mps.driver_allocated_memory(), sampled every
    interval seconds. CPU: growth of the process peak RSS during the block
    (0 if the block stayed below an earlier peak).
    """

    def __init__(self, device: str, interval: float = 0.05):
        self.device = device
        self.interval = interval
        self.peak_mb = 0.0
        self.source = "mps_driver" if device == "mps" else "process_rss_delta"
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._rss_before = 0.0

    def _sample_mps(self) -> None:
        import torch

        while True:
            current = torch.mps.driver_allocated_memory() / (1024 * 1024)
            self.peak_mb = max(self.peak_mb, current)
            if self._stop.wait(self.interval):
                break

    def __enter__(self) -> "MemoryProbe":
        if self.device == "mps":
            self._thread = threading.Thread(target=self._sample_mps, daemon=True)
            self._thread.start()
        else:
            self._rss_before = _rss_peak_mb()
        return self

    def __exit__(self, *exc) -> None:
        if self._thread is not None:
            self._stop.set()
            self._thread.join()
        else:
            self.peak_mb = max(0.0, _rss_peak_mb() - self._rss_before)


class Timer:
    def __enter__(self) -> "Timer":
        self._start = time.perf_counter()
        return self

    def __exit__(self, *exc) -> None:
        self.seconds = time.perf_counter() - self._start


def sync(device: str) -> None:
    """Wait for queued GPU work so timings and memory are accurate."""
    import torch

    if device == "mps":
        torch.mps.synchronize()
