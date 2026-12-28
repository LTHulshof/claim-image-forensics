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


DEVICES = ("mps", "cuda", "cpu")
_warned_unsupported_gpus: set[str] = set()


def cuda_usable() -> bool:
    """True when CUDA is available and this torch build has kernels for the GPU.

    torch.cuda.is_available() is also True for a GPU the build no longer supports
    (for example a Pascal card with a CUDA 13 build); every kernel then fails.
    Kernels compiled for sm_XY run on any GPU with the same major version and a
    minor version >= Y; PTX (compute_XY) runs on any GPU >= X.Y.
    """
    import torch

    if not torch.cuda.is_available():
        return False
    capability = torch.cuda.get_device_capability(0)
    for arch in torch.cuda.get_arch_list():
        kind, _, number = arch.partition("_")
        if not number.isdigit() or len(number) < 2:
            continue
        built = (int(number[:-1]), int(number[-1]))
        if kind == "sm" and built[0] == capability[0] and built[1] <= capability[1]:
            return True
        if kind == "compute" and built <= capability:
            return True
    name = torch.cuda.get_device_name(0)
    if name not in _warned_unsupported_gpus:
        _warned_unsupported_gpus.add(name)
        log.warning("CUDA GPU %s (compute capability %d.%d) is not supported by this torch build (%s); "
                    "see README, Install on Linux / WSL with an NVIDIA GPU", name, *capability,
                    " ".join(torch.cuda.get_arch_list()))
    return False


def available_devices() -> list[str]:
    """Usable devices, fastest first: MPS (Apple GPU), CUDA (NVIDIA GPU), then CPU."""
    import torch

    devices = ["mps"] if torch.backends.mps.is_available() else []
    if cuda_usable():
        devices.append("cuda")
    return devices + ["cpu"]


def select_device(preferred: str | None = None) -> str:
    """Return the first available of MPS, CUDA, CPU. FORENSICS_DEVICE or preferred overrides."""
    preferred = (preferred or os.environ.get("FORENSICS_DEVICE") or "auto").lower()
    if preferred not in ("auto", *DEVICES):
        raise ValueError(f"unknown device '{preferred}'; use auto, mps, cuda or cpu")
    if preferred == "cpu":
        return "cpu"
    available = available_devices()
    if preferred == "auto":
        return available[0]
    if preferred not in available:
        log.warning("%s requested but not available; falling back to CPU", preferred.upper())
        return "cpu"
    return preferred


def free_memory() -> None:
    """Return memory of dropped models to the system, so a reload does not hold two copies."""
    import gc

    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


@dataclass(frozen=True)
class DtypeDecision:
    name: str     # "fp32" or "fp16"
    reason: str

    @property
    def torch_dtype(self):
        import torch

        return torch.float16 if self.name == "fp16" else torch.float32


def fp16_validation_ok(model_key: str, checksums: dict[str, str], models_dir: Path = MODELS_DIR,
                       device: str | None = None) -> tuple[bool, str]:
    """FP16 is allowed only if a passed validation exists for these exact checkpoints.

    With device given, the validation must also have run on that device: FP16
    numerics differ between MPS, CUDA and CPU kernels.
    """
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
    if device is not None and report.get("device") != device:
        return False, f"FP16 was validated on {report.get('device', 'an unknown device')}, not on {device}"
    return True, f"FP16 validated on {report['n_images']} images ({report.get('date', '?')})"


def resolve_dtype(requested: str, model_key: str, checksums: dict[str, str],
                  models_dir: Path = MODELS_DIR, device: str | None = None) -> DtypeDecision:
    if requested == "fp32":
        return DtypeDecision("fp32", "default")
    if requested != "fp16":
        raise ValueError("dtype must be fp32 or fp16")
    ok, why = fp16_validation_ok(model_key, checksums, models_dir, device)
    return DtypeDecision("fp16", why) if ok else DtypeDecision("fp32", f"FP16 refused: {why}")


def _rss_peak_mb() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (1024 * 1024) if sys.platform == "darwin" else peak / 1024  # bytes on macOS, KiB on Linux


class MemoryProbe:
    """Peak memory during a block.

    MPS: the maximum of torch.mps.driver_allocated_memory(), sampled every
    interval seconds. CUDA: torch.cuda.max_memory_reserved() over the block,
    the memory PyTorch holds on the GPU (tensors plus its cache, without the
    CUDA context of a few hundred MB). CPU: growth of the process peak RSS
    during the block (0 if the block stayed below an earlier peak).
    """

    SOURCES = {"mps": "mps_driver", "cuda": "cuda_reserved"}

    def __init__(self, device: str, interval: float = 0.05):
        self.device = device
        self.interval = interval
        self.peak_mb = 0.0
        self.source = self.SOURCES.get(device, "process_rss_delta")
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
        elif self.device == "cuda":
            import torch

            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        else:
            self._rss_before = _rss_peak_mb()
        return self

    def __exit__(self, *exc) -> None:
        if self._thread is not None:
            self._stop.set()
            self._thread.join()
        elif self.device == "cuda":
            import torch

            torch.cuda.synchronize()
            self.peak_mb = torch.cuda.max_memory_reserved() / (1024 * 1024)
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
    elif device == "cuda":
        torch.cuda.synchronize()
