"""Build detectors by key, recording load time and memory."""
from __future__ import annotations

from dataclasses import dataclass, field

from forensics import runtime
from forensics.dinolizer import DinolizerDetector
from forensics.probe import ProbeDetector

MODEL_KEYS = ("probe", "dinolizer")
MODEL_NAMES = {"probe": ProbeDetector.name, "dinolizer": DinolizerDetector.name}


@dataclass
class Settings:
    device: str = "cpu"
    dtype: str = "fp32"
    image_batch_size: int = 4
    probe_patch_batch_size: int = 8
    dinolizer_window_batch_size: int = 4

    def __post_init__(self):
        for name in ("image_batch_size", "probe_patch_batch_size", "dinolizer_window_batch_size"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be >= 1")


@dataclass
class Loaded:
    detector: object
    load_s: float = 0.0
    load_mem_mb: float = 0.0
    extra: dict = field(default_factory=dict)


def build(key: str, settings: Settings) -> Loaded:
    with runtime.MemoryProbe(settings.device) as mem, runtime.Timer() as timer:
        if key == "probe":
            detector = ProbeDetector(settings.device, settings.dtype, settings.probe_patch_batch_size)
        elif key == "dinolizer":
            detector = DinolizerDetector(settings.device, settings.dtype, settings.dinolizer_window_batch_size)
        else:
            raise ValueError(f"unknown model '{key}'")
    return Loaded(detector, timer.seconds, mem.peak_mb)
