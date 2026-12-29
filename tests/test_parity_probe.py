"""Weight-gated: PROBE adapter vs unmodified upstream evaluate_dino.py, and MPS vs CPU."""
import json
import os
import subprocess
from pathlib import Path
import sys

import pytest

from conftest import REPO, reference_dir
from forensics import MODELS_DIR, images, probe, runtime

pytestmark = pytest.mark.weights


def _thread_env():
    """Pass a CPU thread limit (OMP_NUM_THREADS) through to the upstream reference run."""
    return {k: os.environ[k] for k in ("OMP_NUM_THREADS",) if k in os.environ}

UPSTREAM_SCRIPT = r"""
import json, sys, types
import torch
import transformers  # noqa: F401  (imported first: its availability check must see the real, absent matplotlib)
mpl = types.ModuleType("matplotlib"); plt = types.ModuleType("matplotlib.pyplot"); mpl.pyplot = plt
sys.modules["matplotlib"] = mpl; sys.modules["matplotlib.pyplot"] = plt   # imported, never used for evaluation
from forensics import upstream
upstream.ensure_on_path(upstream.PROBE)
import evaluate_dino as ev
from torch.utils.data import DataLoader
from model.dino_classifier import dino_classifier

real, fake, ckpt, backbone = sys.argv[1:5]
params = dict(blur_prob=0.0, blur_sig_min=0.0, blur_sig_max=3.0, blur_sig=0.0, jpeg_prob=0.0, jpeg_quality_min=60,
              jpeg_quality_max=100, jpeg_quality=100, cutout_prob=0.0, cutout_ratio_min=0.1, cutout_ratio_max=0.5,
              noise_prob=0.0, noise_std_min=0.0, noise_std_max=50.0, noise_std=0.0, resize_prob=0.0,
              resize_scale_min=0.5, resize_scale_max=2.0, resize_scale=1.0, pad_mode="repeat")
ev.dataset = ev.EvaluateDataset([real, fake], crop_size=336, fake_equal_real=False, data_augment_params=params)
# batch_size 1: each image's score is the mean of its own patches, so the batch size does not change the
# result, and 8 images' patches at once need several GB in DINOv2-large's attention on CPU.
loader = DataLoader(ev.dataset, batch_size=1, shuffle=False, num_workers=0, collate_fn=ev.collate_fn)
model = dino_classifier(model_name=backbone, classifier_type="linear", feature_pooling="cls")
model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True)["model_state_dict"], strict=True)
model.eval()
*_, y_true, y_pred, _ = ev.evaluate(model, loader)
print("JSON" + json.dumps(dict(zip(ev.dataset.image_paths, [float(p) for p in y_pred]))))
"""


MAX_SIDE = 1024        # the documented measurements used the genuine photos scaled to at most 1024 px
SUFFIXES = (".jpg", ".jpeg", ".png")


def _scaled_copy(src_dir: Path, dst_dir: Path, max_side: int = MAX_SIDE) -> Path:
    """Copies of the images with the long side at most max_side; smaller images are copied unchanged.

    scripts/fetch_validation_images.py keeps the full-resolution originals (up to 4825 x 2960). Upstream
    and the adapter both read these copies, so the comparison stays exact; EXIF is dropped (no rotation).
    """
    from PIL import Image

    dst_dir.mkdir(parents=True)
    for path in sorted(src_dir.iterdir()):
        if path.suffix.lower() not in SUFFIXES:
            continue
        with Image.open(path) as image:
            if max(image.size) <= max_side:
                (dst_dir / path.name).write_bytes(path.read_bytes())
                continue
            image = image.convert("RGB")
            image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
            image.save(dst_dir / path.name, quality=95)
    return dst_dir


@pytest.fixture(scope="module")
def folders(tmp_path_factory):
    real, fake = reference_dir() / "real", reference_dir() / "fake"
    if not (real.is_dir() and fake.is_dir()):
        pytest.skip(f"reference images missing: {real} and {fake}")
    return _scaled_copy(real, tmp_path_factory.mktemp("parity") / "real"), fake


def _adapter_scores(device, paths):
    detector = probe.ProbeDetector(device=device)
    assert detector.available, detector.unavailable_reason
    return {str(p): detector.predict(images.load_image(p.read_bytes())).score for p in paths}


def test_adapter_matches_upstream_on_cpu(weights_ready, no_network, folders, record):
    real, fake = folders
    out = subprocess.run(
        [sys.executable, "-c", UPSTREAM_SCRIPT, str(real), str(fake),
         str(MODELS_DIR / probe.CHECKPOINT), str(MODELS_DIR / probe.BACKBONE_DIR)],
        capture_output=True, text=True, cwd=REPO,
        env={"PYTHONPATH": str(REPO), "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "PATH": "/usr/bin:/bin",
             "NO_ALBUMENTATIONS_UPDATE": "1", "CUDA_VISIBLE_DEVICES": "", **_thread_env()},
    )
    assert out.returncode == 0, out.stderr[-2000:]
    upstream_scores = json.loads(out.stdout.split("JSON", 1)[1])
    paths = [p for folder in folders for p in sorted(folder.iterdir())
             if p.suffix.lower() in SUFFIXES]
    ours = _adapter_scores("cpu", paths)
    diffs = {Path(p).name: abs(ours[p] - s) for p, s in upstream_scores.items()}
    record("probe_vs_upstream_cpu", {"n_images": len(diffs), "max_abs_score_diff": max(diffs.values()),
                                     "mean_abs_score_diff": sum(diffs.values()) / len(diffs),
                                     "per_image": {n: {"upstream": upstream_scores[p], "adapter": ours[p]}
                                                   for n, p in zip(diffs, upstream_scores)}})
    for path, score in upstream_scores.items():
        assert ours[path] == pytest.approx(score, abs=1e-3), path


GPUS = [pytest.param(gpu, marks=pytest.mark.skipif(gpu not in runtime.available_devices(),
                                                 reason=f"{gpu.upper()} not available"))
        for gpu in ("mps", "cuda")]


@pytest.mark.parametrize("gpu", GPUS)
def test_gpu_matches_cpu(gpu, weights_ready, no_network, folders, record):
    paths = [p for folder in folders for p in sorted(folder.iterdir())
             if p.suffix.lower() in SUFFIXES]
    cpu, gpu_scores = _adapter_scores("cpu", paths), _adapter_scores(gpu, paths)
    diffs = {Path(p).name: abs(gpu_scores[p] - cpu[p]) for p in cpu}
    record(f"probe_{gpu}_vs_cpu", {"n_images": len(diffs), "max_abs_score_diff": max(diffs.values()),
                                "mean_abs_score_diff": sum(diffs.values()) / len(diffs)})
    for path in cpu:
        assert gpu_scores[path] == pytest.approx(cpu[path], abs=0.01), path
