"""PROBE-DINOv2 adapter: image-level AI-generated score.

Reproduces the per-image path of upstream inference/evaluate_dino.py at its
default settings (all augmentation probabilities 0, pad_mode 'repeat',
ImageNet normalisation, non-overlapping crop_size patches via unfold, mean
patch logit, sigmoid). Only device, dtype and patch batching differ; see
docs/upstream-changes.md.
"""
from __future__ import annotations

import json
import math

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image

from forensics import MODELS_DIR, checkpoints, runtime, upstream
from forensics.results import THRESHOLD, ProbeResult, RunInfo

CROP_SIZE = 336
CHECKPOINT = "probe/DINOv2_best_model_step_34999.pth"
BACKBONE_DIR = "dinov2-with-registers-large"
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
_TRANSFORM = T.Compose([T.ToTensor(), T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)])


def pad_image_repeat(img: Image.Image, size: int = CROP_SIZE) -> Image.Image:
    """Upstream util.pad_image(mode='repeat'): tile small images up to size."""
    width, height = img.size
    if width >= size and height >= size:
        return img
    reps_w = max(1, (size + width - 1) // width)
    reps_h = max(1, (size + height - 1) // height)
    new_img = Image.new("RGB", (width * reps_w, height * reps_h))
    for i in range(reps_h):
        for j in range(reps_w):
            new_img.paste(img, (j * width, i * height))
    return new_img


def normalised(image: Image.Image, crop_size: int = CROP_SIZE) -> torch.Tensor:
    """The [3, H, W] tensor PROBE cuts its tiles from (repeat-padded, ImageNet-normalised)."""
    img = Image.fromarray(np.array(image.convert("RGB")))
    return _TRANSFORM(pad_image_repeat(img, crop_size))


def preprocess(image: Image.Image, crop_size: int = CROP_SIZE) -> torch.Tensor:
    """Image -> [num_patches, 3, crop, crop], as upstream data_augment('fix') + generate_sliding_patches."""
    return regular_patches(normalised(image, crop_size), crop_size)


def regular_patches(tensor: torch.Tensor, crop_size: int = CROP_SIZE) -> torch.Tensor:
    """Upstream's non-overlapping unfold, row-major; the remainder is dropped."""
    c, h, w = tensor.shape
    if h < crop_size or w < crop_size:
        return torch.zeros(0, 3, crop_size, crop_size)
    patches = tensor.unfold(1, crop_size, crop_size).unfold(2, crop_size, crop_size)
    return patches.permute(1, 2, 0, 3, 4).contiguous().view(-1, c, crop_size, crop_size)


def edge_patches(tensor: torch.Tensor, tiles: list[tuple[int, int, str]],
                 crop_size: int = CROP_SIZE) -> torch.Tensor:
    """[n, 3, crop, crop] slices of the same tensor at the edge-tile positions."""
    if not tiles:
        return torch.zeros(0, tensor.shape[0], crop_size, crop_size)
    return torch.stack([tensor[:, y:y + crop_size, x:x + crop_size] for x, y, _ in tiles]).contiguous()


def tile_grid(width: int, height: int, crop_size: int = CROP_SIZE) -> tuple[int, int, bool]:
    """(rows, cols, padded) of the tiles preprocess() produces, from the image size alone.

    Mirrors pad_image_repeat (repeat only when a side is under crop_size) and
    the non-overlapping unfold, which drops any remainder.
    """
    padded = width < crop_size or height < crop_size
    reps_w = max(1, (crop_size + width - 1) // width) if padded else 1
    reps_h = max(1, (crop_size + height - 1) // height) if padded else 1
    return (height * reps_h) // crop_size, (width * reps_w) // crop_size, padded


def tiled_size(width: int, height: int, crop_size: int = CROP_SIZE) -> tuple[int, int]:
    """(width, height) of the image PROBE tiles: the original, or the repeat-padded image."""
    rows, cols, padded = tile_grid(width, height, crop_size)
    if not padded:
        return width, height
    reps_w = max(1, (crop_size + width - 1) // width)
    reps_h = max(1, (crop_size + height - 1) // height)
    return width * reps_w, height * reps_h


def edge_tiles(width: int, height: int, crop_size: int = CROP_SIZE) -> list[tuple[int, int, str]]:
    """(x, y, kind) of the extra tiles that cover the remainder unfold drops (our addition).

    Right tiles (one per regular row, top to bottom), then bottom tiles (one per
    regular column, left to right), then the bottom-right corner. Each is anchored
    to the edge of the tiled image, so it uses original pixels and overlaps its
    regular neighbour; none repeats a regular position.
    """
    rows, cols, _ = tile_grid(width, height, crop_size)
    if not rows or not cols:
        return []
    tw, th = tiled_size(width, height, crop_size)
    right, bottom = tw % crop_size, th % crop_size
    tiles = []
    if right:
        tiles += [(tw - crop_size, r * crop_size, "right") for r in range(rows)]
    if bottom:
        tiles += [(c * crop_size, th - crop_size, "bottom") for c in range(cols)]
    if right and bottom:
        tiles.append((tw - crop_size, th - crop_size, "corner"))
    return tiles


def all_tiles(width: int, height: int, crop_size: int = CROP_SIZE) -> list[tuple[int, int, str]]:
    """Regular tiles in unfold order (kind "regular"), then the edge tiles."""
    rows, cols, _ = tile_grid(width, height, crop_size)
    regular = [(c * crop_size, r * crop_size, "regular") for r in range(rows) for c in range(cols)]
    return regular + edge_tiles(width, height, crop_size)


def coverage_mask(width: int, height: int, tiles: list[tuple[int, int, str]],
                  crop_size: int = CROP_SIZE) -> np.ndarray:
    """Boolean (height, width) mask of original pixels inside at least one tile.

    For a padded image the original sits at the top-left of the tiled image, so
    tiles are clipped to it.
    """
    mask = np.zeros((height, width), dtype=bool)
    for x, y, _ in tiles:
        mask[y:y + crop_size, x:x + crop_size] = True
    return mask


def aggregate(logits: torch.Tensor) -> tuple[float, float]:
    """Mean patch logit -> (logit, sigmoid score). No patches -> logit 0, as upstream."""
    if logits.numel() == 0:
        return 0.0, 0.5
    mean = float(logits.float().mean())
    return mean, 1.0 / (1.0 + math.exp(-mean))


def refuse_remote_code(config_path) -> None:
    """Never execute model code from a config: refuse configs that declare custom code.

    transformers only runs such code with trust_remote_code=True, which upstream
    never passes; this check makes the guarantee explicit and local.
    """
    config = json.loads(open(config_path, encoding="utf-8").read())
    if "auto_map" in config or config.get("trust_remote_code"):
        raise checkpoints.IntegrityError(f"{config_path} declares custom model code; refusing to load")


class ProbeDetector:
    key = "probe"
    name = "PROBE-DINOv2"

    def __init__(self, device: str = "cpu", dtype: str = "fp32", patch_batch_size: int = 8,
                 models_dir=MODELS_DIR, model: torch.nn.Module | None = None):
        if patch_batch_size < 1:
            raise ValueError("patch_batch_size must be >= 1")
        self.device = device
        self.patch_batch_size = patch_batch_size
        self.models_dir = models_dir
        self.unavailable_reason: str | None = None
        self.dtype = runtime.DtypeDecision("fp32", "default")
        self.checksums: dict[str, str] = {}
        self.model = model
        if model is not None:  # pre-built module (tests)
            self.model = model.to(device).eval()
            return
        try:
            self._load(dtype)
        except (checkpoints.IntegrityError, upstream.UpstreamMissing, OSError) as exc:
            self.unavailable_reason = str(exc)
        except RuntimeError as exc:  # e.g. checkpoint keys do not match the installed library version
            self.unavailable_reason = f"model failed to load: {str(exc).splitlines()[0]}"

    @property
    def available(self) -> bool:
        return self.model is not None

    def _load(self, requested_dtype: str) -> None:
        manifest = checkpoints.load_manifest(self.models_dir)
        backbone_dir = self.models_dir / BACKBONE_DIR
        for rel in (f"{BACKBONE_DIR}/model.safetensors", f"{BACKBONE_DIR}/config.json"):
            if rel not in manifest:
                raise checkpoints.IntegrityError(f"{rel} not downloaded; run scripts/setup_models.py")
            checkpoints.verify_file(self.models_dir / rel, manifest[rel])
        refuse_remote_code(backbone_dir / "config.json")
        upstream.ensure_on_path(upstream.PROBE)
        runtime.go_offline()
        from model.dino_classifier import dino_classifier  # upstream, unmodified

        model = dino_classifier(model_name=str(backbone_dir), classifier_type="linear", feature_pooling="cls")
        state = checkpoints.safe_torch_load(self.models_dir / CHECKPOINT, self.models_dir)
        model.load_state_dict(state["model_state_dict"], strict=True)
        self.checksums = {rel: manifest[rel]["sha256"] for rel in (CHECKPOINT, f"{BACKBONE_DIR}/model.safetensors")}
        self.dtype = runtime.resolve_dtype(requested_dtype, self.key, self.checksums, self.models_dir,
                                           self.device)
        self.model = model.to(self.device, dtype=self.dtype.torch_dtype).eval()

    @torch.no_grad()
    def patch_logits(self, patches: torch.Tensor) -> torch.Tensor:
        outputs = []
        dtype = next(self.model.parameters()).dtype
        for start in range(0, patches.shape[0], self.patch_batch_size):
            batch = patches[start:start + self.patch_batch_size].to(self.device, dtype=dtype)
            outputs.append(self.model(batch).squeeze(-1).float().cpu())
        return torch.cat(outputs) if outputs else torch.zeros(0)

    def predict(self, image: Image.Image) -> ProbeResult:
        if not self.available:
            raise RuntimeError(f"{self.name} unavailable: {self.unavailable_reason}")
        tensor = normalised(image)
        patches = regular_patches(tensor)
        rows, cols, padded = tile_grid(*image.size)
        if rows * cols != patches.shape[0]:
            raise RuntimeError(f"tile grid {rows}x{cols} does not match {patches.shape[0]} patches")
        edges = edge_tiles(*image.size) if patches.shape[0] else []
        # Regular tiles are batched exactly as in a regular-only run, and the edge tiles
        # get their own batches after them: on CPU a tile's logit can change in the last
        # bits with its batch-mates, and the regular logits feed the upstream score.
        with runtime.MemoryProbe(self.device) as mem, runtime.Timer() as timer:
            logits = self.patch_logits(patches)
            extra = self.patch_logits(edge_patches(tensor, edges))
            runtime.sync(self.device)
        logit, score = aggregate(logits)
        return ProbeResult(
            score=score, logit=logit,
            label="AI-generated" if score > THRESHOLD else "real",
            n_patches=int(patches.shape[0]),
            run=RunInfo(timer.seconds, self.device, self.dtype.name, mem.peak_mb, mem.source),
            tile_logits=[float(v) for v in logits], tile_rows=rows, tile_cols=cols,
            tile_size=CROP_SIZE, padded=padded, image_size=image.size,
            edge_logits=[float(v) for v in extra], edge_boxes=list(edges),
        )
