# Upstream changes and compatibility notes

This PoC does not copy or modify upstream code. `scripts/setup_models.py` clones both repositories into the gitignored `third_party/`, pinned to a fixed commit. The adapters import the upstream model classes from there unchanged. They re-implement only the per-image inference path of the upstream scripts, which mix CLI, dataset loops and CUDA calls. Parity tests (`pytest -m weights`) compare the adapters with the unmodified upstream code.

| Upstream | Commit | Used unchanged | Re-implemented in our code |
|----------|--------|----------------|----------------------------|
| [Amamiya-C/PROBE-AIGI-Detection](https://github.com/Amamiya-C/PROBE-AIGI-Detection) | `b415fae` | `inference/model/dino_classifier.py` | per-image path of `inference/evaluate_dino.py` → `forensics/probe.py` |
| [anonyme610/dinolizer](https://github.com/anonyme610/dinolizer) | `3241ce5` | `networks/LORA.py`, `networks/wrapper5crops.py` (incl. `get_config`), `utils/normalization.py` | per-image path of `test.py` → `forensics/dinolizer.py` |

## Licensing status

Neither repository has a licence file, and neither do the PROBE weights on ModelScope. The DinoLizer files `networks/__init__.py` and `utils/normalization.py` carry a GRIP-UNINA (University Federico II of Naples) notice that refers to [LICENSE_OPEN.txt](https://www.grip.unina.it/download/LICENSE_OPEN.txt). That licence allows use for informational and nonprofit purposes only.

The models are run on public test images for functional validation. Running them on customer photographs requires both the licence gate (usage permission confirmed by the authors) and the customer-data gate in `permissions.toml` (see README).

## PROBE-DINOv2 (`forensics/probe.py`)

Method preserved, at `evaluate_dino.py` defaults:
- all augmentation probabilities 0;
- images smaller than 336 tiled with `pad_mode='repeat'`;
- ImageNet normalisation;
- non-overlapping 336×336 patches via `unfold`, with the remainder dropped;
- mean patch logit, then sigmoid;
- label "AI-generated" when the score is > 0.5.

| Change | Reason |
|--------|--------|
| Device `cuda` → MPS/CPU (`forensics/runtime.py`) | Apple Silicon. |
| Patches go through the model in chunks of `probe_patch_batch_size` (default 8), not per DataLoader batch of images | Memory control on large photos; the averaging is unchanged (unit-tested for several batch sizes). |
| `pad_image(mode='repeat')` re-implemented instead of imported | `inference/util.py` imports `matplotlib` at module level (not a dependency here) and `scipy.ndimage.filters` (deprecated, removed in SciPy 2.0). The parity test runs the upstream functions with a stub `matplotlib` module. |
| Backbone loaded from `models/dinov2-with-registers-large` (HF revision `e4c89a4`) | Offline; upstream passes a hub ID. |
| `transformers` pinned to 4.56.0, PROBE's own version (with `huggingface-hub` 0.34.3 and `tokenizers` 0.22.2) | The checkpoint uses transformers 4.x parameter names (`attention.attention.query`, `attention.output.dense`), which transformers 5 renamed. With 4.56.0 the original keys load with `strict=True`; no keys are renamed. |
| `torch.load(weights_only=True)` after a SHA-256 check | Safe loading. Upstream relied on the torch default. |
| FP32 by default; FP16 only after `--validate-fp16` passes | Upstream ran FP32 too. |
| EXIF orientation applied when decoding | Smartphone photos; this is the only preprocessing added beyond upstream. |
| Not used: `EvaluateDataset` sampling (`fake_equal_real`), labels taken from paths, dataset metrics | Dataset evaluation is done in `evaluation/`. |

## DinoLizer (`forensics/dinolizer.py`)

Method preserved:
- the resize rule for images smaller than 504 (area ≈1016², minimum side 504, bicubic);
- 504×504 windows with stride 128, selected by the same loop logic (unit-tested against a literal port);
- normalisation from the weights' `config.yaml` via upstream `get_list_norm`;
- `cls_head` on the patch tokens, skipping CLS and the 4 registers;
- 36×36 → 504 bicubic upsampling, then averaging of overlapping windows;
- softmax over the 3 classes, keeping the class-2 probability;
- binary mask at > 0.5.

| Change | Reason |
|--------|--------|
| Device `cuda:0` → MPS/CPU; `model.half()` → FP32 by default | Apple Silicon. FP16 is enabled only after validation on ≥ 8 images. |
| `timm.create_model(..., pretrained=True)` → `pretrained=False` | Upstream downloads timm weights at runtime. The checkpoint is then loaded with the strict per-module `load_state_dict` of `Wrapper5crops`, which overwrites every parameter, so the result is identical without network access. |
| Windows go through the model in chunks of `dinolizer_window_batch_size` (default 4) instead of 50 | Memory control; the result is unchanged (unit-tested). |
| The continuous class-2 probability is kept as the heatmap, and resized back to the original resolution | Upstream writes only the binary mask, at processing resolution. The parity test compares binary masks at processing resolution (`predict_processed`). |
| Mask and scores computed on the heatmap at the original resolution | So the overlay and the area % match the uploaded photo. |
| Checkpoint loaded with `torch.load(weights_only=True)` after a SHA-256 check | Safe loading. If the Lightning checkpoint needs extra types, they are listed in `CHECKPOINT_ALLOWED_GLOBALS` and recorded here. **Allowlist: none so far** (checkpoint not yet downloaded). |

## Compatibility issues found

- **`einops` dependency:** `networks/LORA.py` imports `einops` (upstream `environment.yml` pins 0.8.1). We pin `einops==0.8.2` (MIT), approved for this purpose. With it, the upstream model classes import unchanged on Python 3.11.
- **Deprecated transform:** `utils/normalization.py` uses `torchvision.transforms.v2.ToTensor`, which is deprecated but still present in torchvision 0.29.2. A unit test checks our default transform against it.
- **Python and CUDA versions:** upstream DinoLizer targets Python 3.9 and CUDA 11.8 (conda). Its model code imports fine on Python 3.11 with timm 1.0.32 (`vit_base_patch14_reg4_dinov2` and `PatchEmbed` are present).
- **PROBE dependencies:** PROBE's `inference/util.py` imports `matplotlib` and deprecated `scipy.ndimage.filters` (see above). `torch.cuda.amp.autocast` is imported but not used in inference.

- **Update check on import:** `albumentations` (imported by DinoLizer's `networks/layers.py` and `wrapper5crops.py`) checks PyPI for a newer version when it is imported. The test socket guard caught this. `NO_ALBUMENTATIONS_UPDATE=1` is set in `runtime.go_offline()` and `run.sh`.
- **transformers 5 parameter names:** the PROBE checkpoint was saved with transformers 4.x names (`attention.attention.query`, `attention.output.dense`), which transformers 5 renamed (`q_proj`, `o_proj`), so a strict load fails under transformers 5. Resolved by pinning PROBE's own versions (transformers 4.56.0, huggingface-hub 0.34.3, tokenizers 0.22.2).
- **No remote code:** upstream calls `AutoModel.from_pretrained` without `trust_remote_code`, so it stays False. In addition, the adapter refuses a backbone `config.json` that declares custom code (`auto_map`).

## Parity test shims (tests only)

These are in `tests/test_parity_*.py`. They never touch the upstream files.

- **PROBE:** the upstream `EvaluateDataset`, `collate_fn` and `evaluate` are imported and called directly, with a stub `matplotlib` module. `fake_equal_real=False` and `num_workers=0` are set for determinism.
- **DinoLizer:** `test.py` runs unchanged as `__main__` in a temporary copy, with three shims:
  - timm `pretrained=False`;
  - `Module.half()` and `Tensor.half()` are no-ops, because FP16 convolutions are unsupported on CPU and upstream ran FP16 on CUDA;
  - `torch.load(weights_only=True)`.
