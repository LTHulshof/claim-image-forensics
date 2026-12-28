"""DinoLizer adapter: localised AI-manipulation heatmap and binary mask.

Reproduces the per-image path of upstream test.py: resize images smaller than
the window (area ~1016^2, min side 504), sliding 504 windows with stride 128
in upstream order, per-window patch logits from cls_head on the patch tokens
(skipping CLS + 4 registers), 36x36 -> 504 bicubic upsampling, overlap
averaging, softmax over 3 classes, class 2 probability. The binary mask is
probability > 0.5, as upstream. The continuous probability is kept as the
heatmap and resized back to the original resolution. Only device, dtype and
window batching differ; see docs/upstream-changes.md.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from scipy.special import softmax

from forensics import MODELS_DIR, checkpoints, regions, runtime, upstream
from forensics.results import THRESHOLD, DinolizerResult, RunInfo

WINDOW = 504
STRIDE = 128
GRID = 36            # 504 / patch 14
N_PREFIX_TOKENS = 5  # CLS + 4 registers
N_CLASSES = 3
MANIPULATED_CLASS = 2
TARGET_AREA = 1016 * 1016
CHECKPOINT = "dinolizer/dinolizer.ckpt"
MODEL_NAME = "BFREE_dino2reg4"  # upstream weights/<MODEL_NAME>/config.yaml (norm_type)
TIMM_ARCH = "vit_base_patch14_reg4_dinov2.lvd142m"
# Extra pickled types allowed when loading the Lightning checkpoint with
# weights_only=True. Kept empty until the real checkpoint shows what it needs;
# every addition is documented in docs/upstream-changes.md.
CHECKPOINT_ALLOWED_GLOBALS: tuple = ()


def processing_size(width: int, height: int, window: int = WINDOW) -> tuple[int, int]:
    """Upstream resize rule for images smaller than the window; others unchanged."""
    if width >= window and height >= window:
        return width, height
    scale = (TARGET_AREA / float(width * height)) ** 0.5
    new_w, new_h = max(1, int(round(width * scale))), max(1, int(round(height * scale)))
    if new_w < window or new_h < window:
        s = max(window / new_w, window / new_h)
        new_w, new_h = int(round(new_w * s)), int(round(new_h * s))
    return new_w, new_h


def window_coords(width: int, height: int, window: int = WINDOW, stride: int = STRIDE) -> list[tuple[int, int, int, int]]:
    """Crop boxes (x0, y0, x1, y1) in upstream test.py order and selection logic."""
    coords = []
    for i in range((width - window) // stride + 2):
        for j in range((height - window) // stride + 2):
            x_edge = i * stride + window >= width and (i - 1) * stride + window != width
            x_inner = not x_edge and (i - 1) * stride + window < width
            y_edge = j * stride + window >= height and (j - 1) * stride + window != height
            y_inner = not y_edge and (j - 1) * stride + window < height
            if x_edge:
                x0 = width - window
            elif x_inner:
                x0 = i * stride
            else:
                continue
            if y_edge:
                y0 = height - window
            elif y_inner:
                y0 = j * stride
            else:
                continue
            coords.append((x0, y0, x0 + window, y0 + window))
    return coords


def default_transform(image: Image.Image) -> torch.Tensor:
    """ImageNet normalisation ('resnet' norm_type in upstream get_list_norm)."""
    arr = torch.from_numpy(np.asarray(image, dtype=np.float32) / 255.0).permute(2, 0, 1)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    return (arr - mean) / std


def probability_map(logit_sum: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Average overlapping logits, softmax over classes, return class-2 probability."""
    averaged = logit_sum / weights[:, :, np.newaxis]
    return softmax(averaged, axis=2)[:, :, MANIPULATED_CLASS].astype(np.float32)


def to_original_size(heatmap: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Resize a processed-resolution heatmap back to (width, height)."""
    if heatmap.shape[1] == size[0] and heatmap.shape[0] == size[1]:
        return heatmap
    resized = Image.fromarray(heatmap, mode="F").resize(size, Image.BILINEAR)
    return np.clip(np.asarray(resized, dtype=np.float32), 0.0, 1.0)


def result_from_heatmap(heatmap: np.ndarray, n_windows: int, run: RunInfo | None) -> DinolizerResult:
    """Upstream mask (> 0.5) plus post-processing only: metrics and regions from the
    full-resolution heatmap and mask, which are returned unchanged."""
    mask = (heatmap > THRESHOLD).astype(np.uint8)
    return DinolizerResult(
        heatmap=heatmap, mask=mask, mean_score=float(heatmap.mean()), n_windows=n_windows, run=run,
        regions=regions.find_regions(mask, heatmap), **regions.detection_metrics(heatmap, mask),
    )


class DinolizerDetector:
    key = "dinolizer"
    name = "DinoLizer"

    def __init__(self, device: str = "cpu", dtype: str = "fp32", window_batch_size: int = 4,
                 models_dir: Path = MODELS_DIR, model: nn.Module | None = None,
                 transform: Callable[[Image.Image], torch.Tensor] | None = None):
        if window_batch_size < 1:
            raise ValueError("window_batch_size must be >= 1")
        self.device = device
        self.window_batch_size = window_batch_size
        self.models_dir = models_dir
        self.transform = transform or default_transform
        self.unavailable_reason: str | None = None
        self.dtype = runtime.DtypeDecision("fp32", "default")
        self.checksums: dict[str, str] = {}
        self.model = None
        if model is not None:  # pre-built module (tests)
            self.model = model.to(device).eval()
            return
        try:
            self._load(dtype)
        except (checkpoints.IntegrityError, upstream.UpstreamMissing, OSError,
                ModuleNotFoundError) as exc:
            self.unavailable_reason = str(exc)
        except RuntimeError as exc:  # e.g. checkpoint keys do not match the installed library version
            self.unavailable_reason = f"model failed to load: {str(exc).splitlines()[0]}"

    @property
    def available(self) -> bool:
        return self.model is not None

    def _load(self, requested_dtype: str) -> None:
        ckpt_path = self.models_dir / CHECKPOINT
        if not ckpt_path.exists():
            raise checkpoints.IntegrityError("DinoLizer weights not downloaded; run scripts/setup_models.py")
        root = upstream.ensure_on_path(upstream.DINOLIZER)
        runtime.go_offline()
        import timm
        from networks.LORA import LoRA_ViT_timm            # upstream, unmodified
        from networks.wrapper5crops import Wrapper5crops, get_config
        from utils.normalization import get_list_norm
        from torchvision.transforms import Compose

        # Only norm_type is used; upstream test.py also takes the checkpoint from --weights.
        _, _, _, norm_type = get_config(MODEL_NAME, weights_dir=str(root / "weights"))
        # pretrained=False: upstream downloads timm weights here, but the strict
        # state-dict load below overwrites every parameter (docs/upstream-changes.md).
        model = timm.create_model(TIMM_ARCH, num_classes=1, pretrained=False)
        model = Wrapper5crops(model, WINDOW, return_features=True)
        model.model = LoRA_ViT_timm(vit_model=model.model, r=64, alpha=64, num_classes=0)
        state = checkpoints.safe_torch_load(ckpt_path, self.models_dir, CHECKPOINT_ALLOWED_GLOBALS)["state_dict"]
        state = {k.replace("net.", ""): v for k, v in state.items()}
        state = {k.replace("model.", ""): v for k, v in state.items()}
        state = {k: v for k, v in state.items() if "pos_weight" not in k}
        model.load_state_dict(state)
        self.transform = Compose(get_list_norm(norm_type))
        manifest = checkpoints.load_manifest(self.models_dir)
        self.checksums = {CHECKPOINT: manifest[CHECKPOINT]["sha256"]}
        self.dtype = runtime.resolve_dtype(requested_dtype, self.key, self.checksums, self.models_dir,
                                           self.device)
        self.model = model.to(self.device, dtype=self.dtype.torch_dtype).eval()

    @torch.no_grad()
    def _window_logits(self, batch: torch.Tensor) -> np.ndarray:
        dtype = next(self.model.parameters()).dtype
        _, features = self.model(batch.to(self.device, dtype=dtype))
        logits = self.model.cls_head(features[:, N_PREFIX_TOKENS:, :])
        logits = logits.view(-1, GRID, GRID, N_CLASSES).permute(0, 3, 1, 2).float()
        logits = nn.Upsample((WINDOW, WINDOW), mode="bicubic")(logits)
        return logits.permute(0, 2, 3, 1).cpu().numpy()

    def predict_processed(self, image: Image.Image) -> tuple[np.ndarray, int]:
        """Class-2 probability at upstream processing resolution, and the window count."""
        size = processing_size(*image.size)
        if size != image.size:
            image = image.resize(size, Image.BICUBIC)
        width, height = image.size
        coords = window_coords(width, height)
        weights = np.zeros((height, width), dtype=np.float32)
        for x0, y0, x1, y1 in coords:
            weights[y0:y1, x0:x1] += 1
        logit_sum = np.zeros((height, width, N_CLASSES), dtype=np.float32)
        for start in range(0, len(coords), self.window_batch_size):
            chunk = coords[start:start + self.window_batch_size]
            batch = torch.stack([self.transform(image.crop(box)) for box in chunk])
            for (x0, y0, x1, y1), logits in zip(chunk, self._window_logits(batch)):
                logit_sum[y0:y1, x0:x1, :] += logits
        return probability_map(logit_sum, weights), len(coords)

    def predict(self, image: Image.Image) -> DinolizerResult:
        if not self.available:
            raise RuntimeError(f"{self.name} unavailable: {self.unavailable_reason}")
        with runtime.MemoryProbe(self.device) as mem, runtime.Timer() as timer:
            processed, n_windows = self.predict_processed(image)
            runtime.sync(self.device)
        return result_from_heatmap(
            to_original_size(processed, image.size), n_windows,
            RunInfo(timer.seconds, self.device, self.dtype.name, mem.peak_mb, mem.source))
