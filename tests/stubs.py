"""Stub models with the upstream interfaces, for tests only."""
import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from forensics import dinolizer as dl
from forensics.dinolizer import DinolizerDetector
from forensics.probe import ProbeDetector


class MeanPixelModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(1))

    def forward(self, x):
        return (x.mean(dim=(1, 2, 3)) * self.scale).unsqueeze(-1)


class BrightRegionModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.cls_head = nn.Identity()
        self.dummy = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        b = x.shape[0]
        bright = (x.mean(dim=1) > 0).to(x.dtype)
        grid = nn.functional.adaptive_avg_pool2d(bright.unsqueeze(1), dl.GRID).view(b, -1)
        logits = torch.stack([torch.zeros_like(grid), torch.zeros_like(grid), 10 * grid - 5], dim=-1)
        prefix = torch.zeros(b, dl.N_PREFIX_TOKENS, 3, dtype=x.dtype, device=x.device)
        return None, torch.cat([prefix, logits], dim=1) + self.dummy


def probe_stub(**kw):
    d = ProbeDetector(model=MeanPixelModel(), **kw)
    d.checksums = {"probe.pth": "abc"}
    return d


def dinolizer_stub(**kw):
    d = DinolizerDetector(model=BrightRegionModel(), **kw)
    d.checksums = {"dinolizer.ckpt": "def"}
    return d


def image(w=600, h=520, seed=0, bright_left=False):
    if bright_left:
        arr = np.zeros((h, w, 3), dtype=np.uint8)
        arr[:, : w // 2] = 255
    else:
        arr = np.random.default_rng(seed).integers(0, 256, (h, w, 3), dtype=np.uint8)
    return Image.fromarray(arr)


PREDICT_CALLS = {"n": 0}


class Counting:
    """Wraps a detector and counts predict() calls."""

    def __init__(self, detector):
        self._detector = detector

    def __getattr__(self, name):
        return getattr(self._detector, name)

    def predict(self, image):
        PREDICT_CALLS["n"] += 1
        return self._detector.predict(image)
