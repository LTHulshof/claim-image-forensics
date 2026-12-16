"""Licence-gated: DinoLizer adapter vs unmodified upstream test.py (binary masks), and MPS vs CPU."""
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest
import torch
import yaml
from PIL import Image

from forensics import images, upstream
from forensics import dinolizer as dl

pytestmark = pytest.mark.weights

# Runs upstream test.py unmodified as __main__, with three documented shims:
# timm pretrained weights off (no runtime download; the strict checkpoint load
# overwrites them), Module.half() as a no-op on CPU (fp16 conv is unsupported
# there; upstream ran fp16 on CUDA), and torch.load with weights_only=True.
SHIM = r"""
import runpy, sys, functools
import timm, torch
_create = timm.create_model
timm.create_model = lambda *a, **k: _create(*a, **{**k, "pretrained": False})
torch.nn.Module.half = lambda self: self
_load = torch.load
torch.load = functools.partial(_load, weights_only=True)
sys.argv = ["test.py", "--folder", sys.argv[1], "--weights", sys.argv[2]]
runpy.run_path("test.py", run_name="__main__")
"""


@pytest.fixture(scope="module")
def examples():
    folder = upstream.checkout_dir(upstream.DINOLIZER) / "image_examples"
    paths = sorted(p for p in folder.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
    if not paths:
        pytest.skip("upstream image_examples missing")
    return paths


def _ours(device, path):
    detector = dl.DinolizerDetector(device=device)
    assert detector.available, detector.unavailable_reason
    prob, _ = detector.predict_processed(images.load_image(path.read_bytes()))
    return prob


def test_binary_mask_matches_upstream_on_cpu(weights_ready, no_network, examples, tmp_path):
    src = upstream.checkout_dir(upstream.DINOLIZER)
    work = tmp_path / "run"
    shutil.copytree(src, work, ignore=shutil.ignore_patterns(".git", "weights", "localization_result"))
    detector = dl.DinolizerDetector(device="cpu")
    assert detector.available, detector.unavailable_reason
    weights_root = detector._config_dir()
    os.symlink(weights_root, work / "weights")
    config = yaml.safe_load((weights_root / dl.MODEL_NAME / "config.yaml").read_text())
    ckpt_path = weights_root / dl.MODEL_NAME / config["weights_file"]
    out = subprocess.run([sys.executable, "-c", SHIM, str(work / "image_examples"), str(ckpt_path)],
                         cwd=work, capture_output=True, text=True,
                         env={"HF_HUB_OFFLINE": "1", "PATH": "/usr/bin:/bin", "PYTHONPATH": str(work)})
    assert out.returncode == 0, out.stderr[-2000:]
    for path in examples:
        theirs = np.array(Image.open(work / "localization_result" / path.name).convert("L")) > 127
        ours = _ours("cpu", path) > dl.THRESHOLD
        assert ours.shape == theirs.shape, path.name
        agreement = (ours == theirs).mean()
        union = (ours | theirs).sum()
        iou = (ours & theirs).sum() / union if union else 1.0
        assert agreement >= 0.995 and iou >= 0.99, f"{path.name}: agreement {agreement:.4f}, IoU {iou:.4f}"


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS not available")
def test_mps_matches_cpu(weights_ready, no_network, examples):
    for path in examples[:3]:
        cpu, mps = _ours("cpu", path), _ours("mps", path)
        assert np.abs(cpu - mps).mean() <= 0.02, path.name
        union = ((cpu > 0.5) | (mps > 0.5)).sum()
        iou = ((cpu > 0.5) & (mps > 0.5)).sum() / union if union else 1.0
        assert iou >= 0.98, path.name
