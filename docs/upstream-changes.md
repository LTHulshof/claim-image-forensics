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
| Device `cuda` → MPS, CUDA or CPU (`forensics/runtime.py`) | Apple Silicon; CUDA on Linux / WSL with a supported NVIDIA GPU (see the CUDA note under compatibility issues). |
| Patches go through the model in chunks of `probe_patch_batch_size` (default 8), not per DataLoader batch of images | Memory control on large photos; the averaging is unchanged (unit-tested for several batch sizes). |
| `pad_image(mode='repeat')` re-implemented instead of imported | `inference/util.py` imports `matplotlib` at module level (not a dependency here) and `scipy.ndimage.filters` (deprecated, removed in SciPy 2.0). The parity test runs the upstream functions with a stub `matplotlib` module. |
| Backbone loaded from `models/dinov2-with-registers-large` (HF revision `e4c89a4`) | Offline; upstream passes a hub ID. |
| `transformers` pinned to 4.56.0, PROBE's own version (with `huggingface-hub` 0.34.3 and `tokenizers` 0.22.2) | The checkpoint uses transformers 4.x parameter names (`attention.attention.query`, `attention.output.dense`), which transformers 5 renamed. With 4.56.0 the original keys load with `strict=True`; no keys are renamed. |
| `torch.load(weights_only=True)` after a SHA-256 check | Safe loading. Upstream relied on the torch default. |
| FP32 by default; FP16 only after `--validate-fp16` passes | Upstream ran FP32 too. |
| EXIF orientation applied when decoding (both adapters) | Smartphone photos; this is the only preprocessing added beyond upstream. Upstream ignores EXIF, so for a photo with an orientation tag the input differs from upstream. The parity images carry no orientation tag. |
| Not used: `EvaluateDataset` sampling (`fake_equal_real`), labels taken from paths, dataset metrics | Dataset evaluation is done in `evaluation/`. |

**Dropped remainder.** Upstream's non-overlapping `unfold` drops every pixel after the last full 336 px tile: up to 335 px at the bottom and right. The upstream score keeps this, because changing its tiles would change the method; the app reports the share it ignores (`probe_unanalysed_pct`). Edge tiles (below) analyse these pixels separately.
- A 4386 × 3272 photo loses the bottom 248 px and the right 18 px (8.0%).
- A 608 × 608 image keeps one tile, so about 70% of it is not analysed.
- An image needs a side under 336 px to be repeat-padded. If only one side is short, the other side can still have a remainder.

**Tile scores (probe-tiles, our addition).** `predict()` keeps the tile logits it already computed, in `unfold` order, with the tile grid. The score, logit and label still come from `aggregate()`. On the 20-image parity set they are bit-identical to before the change (CPU, FP32, `OMP_NUM_THREADS=4`; `scripts/record_probe_baseline.py`, `tests/test_baseline_probe.py`), and the upstream parity test still passes. The highest tile AI probability, tiles > 0.5 and the tile map are reported next to the upstream score; upstream defines none of them.

**Measurement (2026-12-22, MPS, FP32; `scripts/measure_probe_tiles.py`).** The sample is very small, so read these as indications, not validation.

| Set | Result |
|---|---|
| 4 genuine car photos, full resolution (1918–4825 px) | Image score ≤ 0.04 on all four. Highest tile 0.012, **0.984, 0.767, 0.608**: 3 of 4 genuine photos have tiles above 0.5 (4, 4 and 2 tiles). |
| 3 genuine photos with a thin strip of copied AI-generated pixels (3–6 × 140–260 px, ground-truth mask) | The tile containing the strip scores 0.0001, 0.147 and 0.0011, ranking 21/25, 8/117 and 10/12. It is never the highest tile, never above 0.5, and the image score stays ≤ 0.04. |
| 16 upstream DinoLizer examples (DinoLizer's predicted region as a proxy for the edit; 512–1152 px) | Image score > 0.5 on 1 of 16. |

Details for the 16 upstream examples:
- **Single-tile images (6, all 608–640 px):** 30–98% of the edited pixels lie outside that one tile.
- **Edits outside every tile (1 image):** the whole edit is in the unanalysed strips.
- **Multi-tile images with the edit inside tiles (9):**
  - the edited tile is the highest tile in 5 of the 9;
  - it scores above 0.5 in 4 of the 9, and all 4 have an image score below 0.5 (for example 0.9998 against an image score of 0.0023).

Conclusions:
- The highest tile can reveal an object-sized edit that the mean hides.
- At the same time, it is at least as high on genuine full-resolution photos, and it did not react to thin scratch-like strips.
- It therefore stays a secondary indicator, labelled as not validated. Promoting it would need a proper labelled dataset (genuine photos plus real AI-edited claim-like photos with masks).
- The large unanalysed share for 336–671 px images is a structural limit of the upstream method.

**Edge tiles (probe-edge-tiles, our addition).** `edge_tiles()` adds overlapping 336 × 336 tiles anchored to the right edge (one per tile row), the bottom edge (one per tile column) and the bottom-right corner, at most R + C + 1 extra. They are cut from the same normalised tensor as the regular tiles: original pixels, no resizing, mirroring or extra padding (repeat-padded images keep upstream's padding). No position repeats a regular tile, and regular plus edge tiles cover every pixel (unit-tested on 200 random sizes).
- The score, logit, label and `n_patches` still come only from the regular tiles through `aggregate()`.
- Edge tiles run in the same inference step, **in their own batches after the regular tiles**. On CPU a tile's logit can change in the last bits with its batch-mates (measured: −3.910449743 alone vs −3.910449505 batched with edge tiles), so regular tiles keep exactly the batches of a regular-only run.
- Verified: on the 20-image parity set the score and logit are bit-identical to the recorded baseline (CPU, FP32, `OMP_NUM_THREADS=4`); regular logits are bit-identical to a regular-only pass; the upstream parity test passes.
- The highest local AI probability covers regular and edge tiles; the map shows the per-pixel maximum over overlapping tiles.

**Edge-tile measurement (2026-12-22, MPS, FP32; `scripts/measure_probe_tiles.py`).** Again a very small sample: indications, not validation.

| Set | Result |
|---|---|
| 3 genuine photos with AI-generated pixels placed **inside the former blind strip**, as a thin 200 × 6 px strip and as a 160 × 160 px block (6 images) | Every edited pixel is now inside an edge tile (before: none analysed). The covering edge tile scores 0.0001–0.22 (rank 5–35 of 21–140 tiles): never above 0.5, never the highest tile. The highest local probability is unchanged on all 6. |
| 3 scratch-strip photos (edit inside regular tiles) | Unchanged: the edit's best tile is still a regular tile at 0.0001–0.147. |
| 16 upstream DinoLizer examples (predicted region as proxy) | Edited pixels outside every tile: before up to 100% of an edit, now 0 on all 16. The highest local probability rises on 6 images, each time from an edge tile covering the edit: 0.206 → 0.848, 0.020 → 0.859, 0.0001 → 0.310, 0.0001 → 0.162, 0.206 → 0.627, 0.938 → 0.991. Images with a tile above 0.5: 5 → 8 of 16. The image whose whole edit lay in the dropped strips (`000000563809`) is now covered, but its edge tile scores 0.0013. |
| 4 genuine photos, full resolution | The highest local probability is unchanged on all four (0.012, 0.984, 0.767, 0.608): edge tiles added no new false positive here. |

Extra time per image (edge tiles, MPS): 1.1–3.9 s on the genuine full-resolution photos (+9 to +23 tiles on 12–117), 0.4–1.1 s on the 512–1152 px examples (+3 to +7 tiles on 1–9). Relative cost is highest for small images: a 608 × 608 image goes from 1 to 4 tiles.

Conclusions:
- Edge tiles close the blind spot: an object-sized edit near the bottom or right edge now reaches a tile, which raised 3 upstream examples above 0.5.
- They do not make PROBE sensitive to thin strips or small blocks; DinoLizer remains the tool for small local edits.
- The highest local probability stays a secondary, unvalidated indicator.

**Pixel weights (probe-weighted-scores, our addition).** `ProbeResult.tile_weights` gives each tile the share of its 336 × 336 pixels that no earlier tile covers: regular 1, right r/336, bottom b/336, corner r·b/336², with r and b the right and bottom remainders of the tiled image (read from the edge boxes, so padded images use the padded size, as the boxes do). They add up to the tiled area / 336², so every pixel counts once.
- `weighted_score`: sigmoid of the weighted mean logit over all tiles. It is upstream's score extended to the whole image. Without edge tiles it returns `score` itself, because the definition is the same and upstream takes its mean in float32.
- `average_tile_probability`: weighted mean of the tile probabilities.
- Both are information only. `score`, `logit` and `label` are untouched, and the model code did not change.
- On the 501-image benchmark sample, the pixel-weighted score had ROC AUC 0.884 against 0.882 for the upstream score, with 8 of 501 labels at 0.5 different: within chance at this sample size.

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
| Device `cuda:0` → MPS, CUDA or CPU; `model.half()` → FP32 by default | Apple Silicon; CUDA on Linux / WSL. FP16 is enabled only after validation on ≥ 8 images, on the same device. |
| `timm.create_model(..., pretrained=True)` → `pretrained=False` | Upstream downloads timm weights at runtime. The checkpoint is then loaded with the strict per-module `load_state_dict` of `Wrapper5crops`, which overwrites every parameter, so the result is identical without network access. |
| Windows go through the model in chunks of `dinolizer_window_batch_size` (default 4) instead of 50 | Memory control; the result is unchanged (unit-tested). |
| The continuous class-2 probability is kept as the heatmap, and resized back to the original resolution | Upstream writes only the binary mask, at processing resolution. The parity test compares binary masks at processing resolution (`predict_processed`). |
| Mask and scores computed on the heatmap at the original resolution | So the overlay and the area % match the uploaded photo. |
| Checkpoint loaded with `torch.load(weights_only=True)` after a SHA-256 check | Safe loading. **Allowlist: none needed**: the downloaded checkpoint loads with `weights_only=True` as is. |
| Weights stored as `models/dinolizer/dinolizer.ckpt`; `norm_type` read from the pinned upstream `weights/BFREE_dino2reg4/config.yaml` | The Nextcloud share serves one torch checkpoint, not an archive. Upstream `test.py` likewise takes the checkpoint from `--weights` and uses the config only for `norm_type` (`resnet`). |

**"Upscaled to at least 1016 × 1016" vs the code.** The method has been described to us as "small images are upscaled to at least 1016 × 1016". That wording has not been checked against the paper text. The published `test.py` does something narrower:
- It resizes only when one side is under 504 px.
- It then scales to an area of about 1016², keeping the aspect ratio, with a minimum side of 504.
- Images with both sides ≥ 504 are processed at their own resolution. A 640 × 512 photo gets 6 windows.

We follow the code, because the published weights and the reported results come from it.

**Post-processing and display only (dinolizer-display).** These steps all happen after `predict_processed` and `to_original_size`, which are unchanged:
- the highest local AI probability, the secondary metrics and the regions are computed from the full-resolution heatmap and mask in `result_from_heatmap`;
- display uses max pooling, probability-dependent overlay opacity, mask outlines and region crops.

None of these feed back into the heatmap, the mask, the CSV scores or the evaluation. Upstream defines no image-level score; ours is reported in addition to its output.

Verified after the change:
- **Upstream parity:** the parity test still gives mask IoU 1.0.
- **Bit-identical probability maps:** the full-resolution maps of the 16 upstream examples equal, bit for bit, those recorded before the change (CPU, FP32, `OMP_NUM_THREADS=4`; `scripts/record_dinolizer_baseline.py`, `tests/test_baseline_dinolizer.py`).

## Compatibility issues found

- **`einops` dependency:** `networks/LORA.py` imports `einops` (upstream `environment.yml` pins 0.8.1). We pin `einops==0.8.2` (MIT), approved for this purpose. With it, the upstream model classes import unchanged on Python 3.11.
- **Deprecated transform:** `utils/normalization.py` uses `torchvision.transforms.v2.ToTensor`, which is deprecated but still present in torchvision 0.29.2. A unit test checks our default transform against it.
- **Python and CUDA versions:** upstream DinoLizer targets Python 3.9 and CUDA 11.8 (conda). Its model code imports fine on Python 3.11 with timm 1.0.32 (`vit_base_patch14_reg4_dinov2` and `PatchEmbed` are present).
- **CUDA builds of PyTorch (Linux / WSL):** the PyPI wheel of the pinned `torch==2.15.0` is built for CUDA 13, which has no kernels for GPUs below compute capability 7.5 (Maxwell, Pascal, Volta). Such a GPU is reported as available, but every kernel fails. `requirements-linux-cuda.txt` therefore pins `torch==2.14.1+cu126` and `torchvision==0.29.1+cu126` from the PyTorch CUDA 12.6 index (kernels down to sm_50); all other pins equal `requirements.txt` (unit-tested). This is a deviation from the approved package set for Linux only. `runtime.cuda_usable()` compares the GPU with the build's architecture list and falls back to CPU with a warning when they do not match. Checked on 2026-12-28 on a GeForce GTX 1050 (2 GB, compute capability 6.1) under WSL2: the unit tests pass, and random-weight forward passes of both backbones fit (PROBE alone peaks at 1.2–1.4 GB; both models loaded together fill the 2 GB). The parity tests pass on CUDA as well (see *Measured differences on CUDA* below).
- **PROBE dependencies:** PROBE's `inference/util.py` imports `matplotlib` and deprecated `scipy.ndimage.filters` (see above). `torch.cuda.amp.autocast` is imported but not used in inference.

- **Update check on import:** `albumentations` (imported by DinoLizer's `networks/layers.py` and `wrapper5crops.py`) checks PyPI for a newer version when it is imported. The test socket guard caught this. `NO_ALBUMENTATIONS_UPDATE=1` is set in `runtime.go_offline()` and `run.sh`.
- **transformers 5 parameter names:** the PROBE checkpoint was saved with transformers 4.x names (`attention.attention.query`, `attention.output.dense`), which transformers 5 renamed (`q_proj`, `o_proj`), so a strict load fails under transformers 5. Resolved by pinning PROBE's own versions (transformers 4.56.0, huggingface-hub 0.34.3, tokenizers 0.22.2).
- **No remote code:** upstream calls `AutoModel.from_pretrained` without `trust_remote_code`, so it stays False. In addition, the adapter refuses a backbone `config.json` that declares custom code (`auto_map`).

## Measured differences (2026-12-16, MacBook Air M5)

These were measured with `pytest -m weights` and `forensics.smoke --validate-fp16`. Images:
- PROBE: 4 CC-licensed damaged-car photos from Wikimedia Commons, scaled to at most 1024 px (since 2026-12-29 the test makes these copies itself: `scripts/fetch_validation_images.py` keeps the originals, up to 4825 × 2960, and upstream's per-batch forward pass over all tiles of those needs about 10 GB on CPU), plus the 16 AI-edited examples from DinoLizer's `image_examples/`.
- DinoLizer: the 16 examples. FP16 used the 16 examples for both models.

The upstream reference runs the unmodified upstream code in FP32 on CPU. All runs used identical images, weights, preprocessing, window size (504) and stride (128).

| Model | Comparison | n | Result |
|-------|-----------|---|--------|
| PROBE | adapter vs upstream `evaluate_dino.py` functions (CPU, FP32) | 20 | max \|Δscore\| 2.5 × 10⁻⁶, mean 3.0 × 10⁻⁷ |
| PROBE | MPS vs CPU (FP32) | 20 | max \|Δscore\| 1.0 × 10⁻⁵, mean 1.6 × 10⁻⁶ |
| PROBE | FP16 vs FP32 (MPS) | 16 | max \|Δscore\| 2.7 × 10⁻³ (criterion ≤ 0.01): **passed** |
| DinoLizer | adapter vs upstream `test.py`: binary mask (CPU, FP32) | 16 | agreement 100%, IoU 1.0 on every image |
| DinoLizer | adapter vs upstream `test.py`: continuous class-2 heatmap | 16 | worst per-image mean \|Δ\| 5.0 × 10⁻⁷, max pixel \|Δ\| 1.1 × 10⁻⁵ |
| DinoLizer | MPS vs CPU (FP32) | 16 | masks identical (IoU 1.0); heatmap worst mean \|Δ\| 5.6 × 10⁻⁷, max pixel \|Δ\| 1.5 × 10⁻⁵ |
| DinoLizer | FP16 vs FP32 (MPS) | 16 | worst heatmap mean \|Δ\| 5.6 × 10⁻⁴ (≤ 0.02), min mask IoU 0.997 (≥ 0.98): **passed** |

## Measured differences on CUDA (2026-12-29, GeForce GTX 1050 under WSL2)

`pytest -m weights` with torch 2.14.1+cu126, the same images and the same criteria as above. The upstream references run with the GPU hidden (`CUDA_VISIBLE_DEVICES=""`), because upstream `evaluate_dino.py` and `test.py` pick CUDA whenever it is available. The upstream PROBE reference runs with a DataLoader batch size of 1 instead of 8; each image's score is the mean of its own tiles, so this does not change the result.

| Model | Comparison | n | Result |
|-------|-----------|---|--------|
| PROBE | adapter vs upstream `evaluate_dino.py` functions (CPU, FP32) | 20 | max \|Δscore\| 4.2 × 10⁻⁸, mean 5.7 × 10⁻⁹ |
| PROBE | CUDA vs CPU (FP32) | 20 | max \|Δscore\| 1.4 × 10⁻⁵, mean 1.6 × 10⁻⁶ (criterion ≤ 0.01) |
| DinoLizer | adapter vs upstream `test.py`: binary mask and heatmap (CPU, FP32) | 16 | masks identical (IoU 1.0); heatmap worst mean \|Δ\| 2.8 × 10⁻⁸, max pixel \|Δ\| 1.2 × 10⁻⁶ |
| DinoLizer | CUDA vs CPU (FP32) | 16 | masks identical (IoU 1.0); heatmap worst mean \|Δ\| 4.7 × 10⁻⁷, max pixel \|Δ\| 1.0 × 10⁻⁵ |

FP16 was not validated on CUDA: GTX 10-series cards compute FP16 very slowly, so FP32 stays the setting there.

The differences between our adapter and upstream are at float32 rounding level. FP32 stays the default. FP16 may now be selected for these exact checkpoints (`models/fp16_validation.json`).

**Upstream's continuous heatmap:** `test.py` writes only binary masks. The parity test records the class-2 probability that upstream's own `softmax` call returns just before thresholding (see shims below). It also checks that thresholding this captured heatmap reproduces the written mask exactly.

## Parity test shims (tests only)

These are in `tests/test_parity_*.py`. They never touch the upstream files.

- **PROBE:** the upstream `EvaluateDataset`, `collate_fn` and `evaluate` are imported and called directly, with a stub `matplotlib` module. `transformers` is imported before the stub, so its own check sees matplotlib as absent. `fake_equal_real=False` and `num_workers=0` are set for determinism.
- **DinoLizer:** `test.py` runs unchanged as `__main__` in a temporary copy, with three shims:
  - timm `pretrained=False`;
  - `Module.half()` and `Tensor.half()` are no-ops, because FP16 convolutions are unsupported on CPU and upstream ran FP16 on CUDA;
  - `torch.load(weights_only=True)`;
  - `scipy.special.softmax` and `cv2.imwrite` are wrapped, to save the continuous class-2 probability next to each mask that upstream writes.
