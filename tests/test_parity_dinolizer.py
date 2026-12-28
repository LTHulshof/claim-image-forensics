"""Weight-gated: DinoLizer adapter vs unmodified upstream test.py (binary masks), and MPS vs CPU."""
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest
from PIL import Image

from forensics import MODELS_DIR, images, runtime, upstream
from forensics import dinolizer as dl

pytestmark = pytest.mark.weights


def _thread_env():
    """Pass a CPU thread limit (OMP_NUM_THREADS) through to the upstream reference run."""
    return {k: os.environ[k] for k in ("OMP_NUM_THREADS",) if k in os.environ}

# Runs upstream test.py unmodified as __main__, with three documented shims:
# timm pretrained weights off (no runtime download; the strict checkpoint load
# overwrites them), Module.half() and Tensor.half() as no-ops on CPU (fp16 conv
# is unsupported there; upstream ran fp16 on CUDA), and torch.load with
# weights_only=True.
SHIM = r"""
import runpy, sys, functools
import timm, torch
_create = timm.create_model
timm.create_model = lambda *a, **k: _create(*a, **{**k, "pretrained": False})
torch.nn.Module.half = lambda self: self
torch.Tensor.half = lambda self: self
_load = torch.load
torch.load = functools.partial(_load, weights_only=True)
# Record upstream's continuous class-2 probability (the softmax it thresholds)
# next to each mask it writes; test.py itself is unchanged.
import numpy as np, scipy.special, cv2
_softmax, _imwrite, _last = scipy.special.softmax, cv2.imwrite, {}
def softmax(x, axis=None):
    out = _softmax(x, axis=axis)
    _last["prob"] = out[:, :, 2].astype(np.float32)
    return out
def imwrite(path, img, *a):
    np.save(path + ".prob.npy", _last.pop("prob"))
    return _imwrite(path, img, *a)
scipy.special.softmax, cv2.imwrite = softmax, imwrite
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


def _iou(a, b):
    union = (a | b).sum()
    return float((a & b).sum() / union) if union else 1.0


def test_binary_mask_matches_upstream_on_cpu(weights_ready, no_network, examples, tmp_path, record):
    src = upstream.checkout_dir(upstream.DINOLIZER)
    work = tmp_path / "run"
    shutil.copytree(src, work, ignore=shutil.ignore_patterns(".git", "localization_result"))
    ckpt_path = MODELS_DIR / dl.CHECKPOINT
    out = subprocess.run([sys.executable, "-c", SHIM, str(work / "image_examples"), str(ckpt_path)],
                         cwd=work, capture_output=True, text=True,
                         env={"HF_HUB_OFFLINE": "1", "NO_ALBUMENTATIONS_UPDATE": "1", "PATH": "/usr/bin:/bin",
                              "PYTHONPATH": str(work), "CUDA_VISIBLE_DEVICES": "", **_thread_env()})
    assert out.returncode == 0, out.stderr[-2000:]
    detector = dl.DinolizerDetector(device="cpu")
    per_image = {}
    for path in examples:
        out = work / "localization_result" / path.name
        theirs_mask = np.array(Image.open(out).convert("L")) > 127
        theirs_prob = np.load(str(out) + ".prob.npy")
        ours_prob, _ = detector.predict_processed(images.load_image(path.read_bytes()))
        ours_mask = ours_prob > dl.THRESHOLD
        assert ours_prob.shape == theirs_prob.shape == theirs_mask.shape, path.name
        assert np.array_equal(theirs_prob > dl.THRESHOLD, theirs_mask), "captured heatmap must match written mask"
        diff = np.abs(ours_prob - theirs_prob)
        per_image[path.name] = {"mask_agreement": float((ours_mask == theirs_mask).mean()),
                                "mask_iou": _iou(ours_mask, theirs_mask),
                                "heatmap_mean_abs_diff": float(diff.mean()), "heatmap_max_abs_diff": float(diff.max()),
                                "upstream_area_pct": float(theirs_mask.mean() * 100)}
    record("dinolizer_vs_upstream_cpu", {
        "n_images": len(per_image),
        "min_mask_agreement": min(v["mask_agreement"] for v in per_image.values()),
        "min_mask_iou": min(v["mask_iou"] for v in per_image.values()),
        "max_heatmap_mean_abs_diff": max(v["heatmap_mean_abs_diff"] for v in per_image.values()),
        "max_heatmap_max_abs_diff": max(v["heatmap_max_abs_diff"] for v in per_image.values()),
        "per_image": per_image})
    for name, m in per_image.items():
        assert m["mask_agreement"] >= 0.995 and m["mask_iou"] >= 0.99, f"{name}: {m}"
        assert m["heatmap_mean_abs_diff"] <= 1e-3, f"{name}: {m}"


GPUS = [pytest.param(gpu, marks=pytest.mark.skipif(gpu not in runtime.available_devices(),
                                                 reason=f"{gpu.upper()} not available"))
        for gpu in ("mps", "cuda")]


@pytest.mark.parametrize("gpu", GPUS)
def test_gpu_matches_cpu(gpu, weights_ready, no_network, examples, record):
    cpu_det, gpu_det = dl.DinolizerDetector(device="cpu"), dl.DinolizerDetector(device=gpu)
    per_image = {}
    for path in examples:
        image = images.load_image(path.read_bytes())
        cpu, acc = cpu_det.predict_processed(image)[0], gpu_det.predict_processed(image)[0]
        per_image[path.name] = {"heatmap_mean_abs_diff": float(np.abs(cpu - acc).mean()),
                                "heatmap_max_abs_diff": float(np.abs(cpu - acc).max()),
                                "mask_iou": _iou(cpu > 0.5, acc > 0.5),
                                "mask_agreement": float(((cpu > 0.5) == (acc > 0.5)).mean())}
    record(f"dinolizer_{gpu}_vs_cpu", {
        "n_images": len(per_image),
        "max_heatmap_mean_abs_diff": max(v["heatmap_mean_abs_diff"] for v in per_image.values()),
        "max_heatmap_max_abs_diff": max(v["heatmap_max_abs_diff"] for v in per_image.values()),
        "min_mask_iou": min(v["mask_iou"] for v in per_image.values()),
        "min_mask_agreement": min(v["mask_agreement"] for v in per_image.values()),
        "per_image": per_image})
    for name, m in per_image.items():
        assert m["heatmap_mean_abs_diff"] <= 0.02 and m["mask_iou"] >= 0.98, f"{name}: {m}"
