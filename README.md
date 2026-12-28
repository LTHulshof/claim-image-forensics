# Claim image forensics (local PoC)

A small local web app that tests whether two research models can spot manipulated car damage photos:

- **PROBE-DINOv2** ([paper](https://arxiv.org/abs/2605.24906), [code](https://github.com/Amamiya-C/PROBE-AIGI-Detection)) gives each image an AI-generated score.
- **DinoLizer** ([paper](https://arxiv.org/abs/2511.20722), [code](https://github.com/anonyme610/dinolizer)) produces a heatmap of AI-manipulated regions and a binary mask.

The question is whether these models detect (a) fully AI-generated damage photos and (b) genuine photos with damage added or exaggerated by AI.

Everything runs on this machine: native Python on macOS with Apple-GPU (MPS) acceleration and a CPU fallback. The app never calls an external inference service, never stores uploaded photos, and sends no telemetry.

> **Licensing.** Neither upstream repository has a licence, and part of the DinoLizer code is under a nonprofit-only licence ([details](docs/upstream-changes.md#licensing-status)). The models can be run on public test images. Running them on customer photographs is blocked until usage permission and customer-data permission are both confirmed (see [Permissions](#permissions)). If a model's weights are missing, the app shows it as *unavailable*; it never shows simulated scores.

## Requirements

- macOS on Apple Silicon (tested on an M-series MacBook Air with 24 GB of memory)
- Python 3.11: `brew install python@3.11`
- About 4 GB of disk space for the weights

## Install (one-time, needs internet)

```bash
./install.sh
```

This script:
- creates `.venv` with Python 3.11;
- installs the exact pinned versions from `requirements.txt`;
- clones both upstream repositories at fixed commits into `third_party/`, which is not committed;
- downloads the weights into `models/` (not committed) over HTTPS, checking their hashes.

```bash
.venv/bin/python scripts/setup_models.py            # download + verify (also run by install.sh)
.venv/bin/python scripts/setup_models.py --verify   # re-check all files later
```

| File | Source | Integrity check |
|------|--------|-----------------|
| PROBE `DINOv2_best_model_step_34999.pth` (1.2 GB) | ModelScope, pinned revision | published SHA-256 |
| `facebook/dinov2-with-registers-large` backbone (Apache-2.0) | Hugging Face, pinned revision | published SHA-256 |
| DinoLizer weights | Université de Lille Nextcloud share | SHA-256 recorded on first download |

Every checkpoint is checked against `models/manifest.json` before each load. It is then loaded with `torch.load(weights_only=True)`.

## Start (offline)

```bash
./run.sh
```

Then open http://localhost:8501. The app listens on 127.0.0.1 only. `run.sh` never installs or downloads anything: it switches Hugging Face, timm and Streamlit to offline mode with telemetry off, then starts Streamlit.

## Using the app

- **Single image:** upload a JPEG or PNG and choose PROBE, DinoLizer or both (they run one after the other). You see:
  - the photo;
  - the PROBE result: the upstream score P(AI-generated) with a label at threshold 0.5, plus a tile map; see [Reading the PROBE output](#reading-the-probe-output);
  - the DinoLizer result: headline score, secondary metrics, overlay (heatmap or mask, with an opacity slider) and zoomed regions; see [Reading the DinoLizer output](#reading-the-dinolizer-output);
  - per model: inference time, device, precision and peak memory.
- **Batch:** upload several images. They are processed in chunks of the *image batch size* (default 4). The results table can be downloaded as CSV. A failing image gets an `error` value and doesn't stop the batch. The detail view shows the same DinoLizer result as a single image.
- **Dataset:** evaluate a local folder (see below), with summary tables and CSV export.

The sidebar holds:
- **Device:** MPS or CPU.
- **Precision:** FP32 by default. FP16 is used only after a passed FP16 validation.
- **Three independent batch sizes:** images per chunk, PROBE patches per forward pass, and DinoLizer windows per forward pass.
- **Data source:** test images (public) or customer photos. Customer photos need both permissions.
- **Permission status** for both gates.
- **Save heatmaps to disk:** off by default. Photos themselves are never saved.

CSV columns: `filename, width, height, probe_score, probe_label, probe_time_s, dinolizer_max, dinolizer_mean, dinolizer_area_pct, dinolizer_time_s, device, error, probe_peak_mem_mb, dinolizer_peak_mem_mb, dtype, dinolizer_regions, dinolizer_largest_region_pct, dinolizer_area_pct_090, dinolizer_top01pct_mean, probe_max_tile_score, probe_tiles, probe_tiles_over_05, probe_unanalysed_pct, probe_edge_tiles, probe_tiles_over_05_edge, probe_coverage_pct, probe_weighted_score, probe_avg_tile_probability`.
- `probe_max_tile_score` is the highest local AI probability over regular and edge tiles; `probe_tiles` and `probe_tiles_over_05` count regular tiles, the `_edge` columns edge tiles.
- `probe_weighted_score` and `probe_avg_tile_probability` are the pixel-weighted score and average tile probability (see the PROBE metrics below).
- `dinolizer_max` is the highest local AI probability.
- `dinolizer_mean` is kept for completeness; it is not a detection score.
- All `*_pct` columns are percentages of the image's pixels.

## Notebook

`notebooks/runtool.ipynb` runs every part of the repository on its own, next to the app: setup, a single image with PROBE and/or DinoLizer, a folder of images, a labelled dataset and the benchmarks.

- **Open it** in VS Code (with the Jupyter extension) and pick the kernel `.venv`. `install.sh` installs the kernel package (`ipykernel`).
- **Parameters:** all of them are in the second cell: source, models, device, dtype, batch sizes, the single-image path and overlay settings, the folder and dataset paths, the benchmark selection (`BENCHMARKS`, `LIMIT`, `SEED`, `THRESHOLD`) and the output folders. Change a value, run that cell, then re-run the section that uses it; there is no need to restart the kernel.
- **Sections:**
  - *Setup* goes offline, checks the gates for `SOURCE` and loads the chosen models once.
  - *Single image* shows PROBE's metrics, tile overlay and tile table, and DinoLizer's metrics, overlay and region table, each in its own cell. The numbers are the app's.
  - *Folder* runs every JPEG/PNG in a folder through the batch code and saves `folder.csv`; one row can be opened in the single-image cells.
  - *Labelled dataset* runs `original/ synthetic/ edited/ benign/` as `python -m evaluation.run`.
  - *Benchmarks* has a dry run (time estimate, nothing written) and a run (resumes when the output folder has predictions).
  - *Free memory* unloads the models.
- **Clean:** cells only call `forensics/notebook.py`, whose helpers call the existing code; nothing is computed in the notebook itself.
- **Before committing, clear all outputs:** they can contain images, and customer photos must never end up in git. A test refuses a notebook with outputs.

## Reading the PROBE output

PROBE cuts the photo into **non-overlapping 336 × 336 px tiles**, scores each tile, and reports `P(AI-generated)` = sigmoid of the **mean** tile score. That upstream score stays the headline and the `probe_score` column.

**Why the mean can hide a small edit.** Take 117 tiles where one tile looks strongly AI-generated and the rest strongly real (logits +5 and −5). The mean gives a score of about 0.007, and the one suspicious tile disappears. The app therefore also shows the tiles themselves.

**Edge tiles** (our addition, not upstream). Upstream drops what is left after the last full tile: up to 335 px at the bottom and right. For photos between 336 and 671 px on a side that is most of the photo (a 608 × 608 image keeps one tile, about 70% dropped). To analyse every pixel, the app adds overlapping 336 × 336 tiles anchored to the edges: one per tile row at the right edge, one per tile column at the bottom edge, and one in the bottom-right corner. They use original pixels (no resizing or padding) and are scored in the same step as the regular tiles. They never enter the upstream score: `P(AI-generated)` stays bit-identical.

**Tile metrics** (our addition, not upstream):

| Metric | Meaning |
|---|---|
| Highest local AI probability | Probability of the most suspicious tile, regular or edge (`probe_max_tile_score`). |
| Tiles > 0.5 | Tiles above 0.5 out of all tiles; the help text splits regular and edge. |
| Coverage | Share of the photo inside at least one tile: 100% (`probe_coverage_pct`). |
| Outside upstream score | Share of the photo outside every regular tile, so ignored by `P(AI-generated)` but analysed by edge tiles (`probe_unanalysed_pct`). |
| Pixel-weighted score (whole image) | The upstream score extended to every pixel: sigmoid of the mean logit over all tiles, with each tile weighted by the share of its pixels no earlier tile covers (`probe_weighted_score`). Without edge tiles it equals `P(AI-generated)`. Tracked for research; the label uses `P(AI-generated)`. |
| Average tile probability (pixel-weighted, incl. edge tiles) | Mean of the tile probabilities with the same weights (`probe_avg_tile_probability`). Information only, not a detection score. |

**Tile weights:** a regular tile weighs 1; a right edge tile r/336, a bottom edge tile b/336 and the corner tile r·b/336², with r and b the widths of the right and bottom strips that only edge tiles see. The weights add up to the image area / 336², so every pixel counts once, although edge tiles overlap their regular neighbours. The *All tiles* table shows each tile's weight.

Tile scores are **not validated** as a localisation signal. In our measurements, genuine photos also had tiles above 0.5, and thin AI strips and small AI blocks were not picked up, inside regular or edge tiles (see `docs/upstream-changes.md`). Treat a high tile as a reason to look closer, never as proof.

**Tile map:**
- Where tiles overlap, each pixel shows the **highest** probability of the tiles covering it (never an average). Colour and opacity follow that probability, so low values leave the photo unchanged; a slider sets the strength.
- Regular tile boundaries are solid grey lines; edge-tile boundaries are dashed.
- The toggle *Show area outside the upstream score* (off by default) lightly hatches the pixels the upstream score ignores.
- A horizontal colour legend underneath the map gives the probability scale (0, 0.25, 0.5, 0.75, 1). Its colours are at full strength; on the photo, lower probabilities are drawn more transparently.
- **Hover:** the map is split into cells along every tile boundary. The tooltip shows the cell's value (the maximum) and every tile covering it, with tile number, kind (regular, right/bottom/corner edge) and probability, plus the cell's pixel box.
- A table under *All tiles* lists every regular and edge tile with its kind.

**Small images:** when a side is under 336 px, PROBE repeats the photo to fill a tile. The tiles then contain copies of the photo, so no tile map is drawn.

## Reading the DinoLizer output

DinoLizer gives every pixel a probability that it was **edited** by AI. That covers an edited part of a real photo; a fully generated image is PROBE's task. The app is built to catch even one small edited area, such as an added scratch, dent or crack. All numbers are computed from the probability map at the photo's **full resolution**, before anything is shrunk for display.

**Headline score:**
- **Highest local AI probability** is the highest pixel probability in the image (`dinolizer_max`).
- It shows *where to look*, not proof: a single false-positive pixel can give a high value.
- Always check the regions and the other metrics.

**Secondary metrics:**

| Metric | Meaning |
|---|---|
| Regions | Number of separate areas with probability > 0.5 (8-connected). Every area counts, however small. |
| Largest region | Size of the largest such area, as % of the image. |
| Area > 0.5 | % of pixels above 0.5, upstream's mask threshold. |
| Area > 0.9 | % of pixels above 0.9. |
| Top-0.1% mean | Mean probability of the 0.1% highest pixels (at least 1 pixel). A secondary diagnostic: a high value with a tiny area means a small but confident spot. |

The mean probability over the whole image is not shown. A small edit barely changes it, so it would hide exactly the manipulations this app looks for.

**Overlay:**
- *Heatmap:* colour strength follows the probability. Pixels near 0 show the photo unchanged, and the slider sets the strength at probability 1.
- *Mask:* areas above 0.5 are tinted at the slider opacity and get a fully opaque outline, so even tiny areas stand out. At 0% opacity you see the plain photo.
- When a large photo is shrunk for display, each screen pixel shows the **highest** value it covers. Thin and single-pixel detections therefore never disappear.

**Regions:**
- Each region gets a zoomed crop: the photo next to the highlighted version, with its peak probability and size.
- Sorting is by **peak probability** by default, or by **area**. At most 6 crops are shown, and the region with the highest peak is always among them.
- *All regions* lists every region.
- Changing the sort, overlay or opacity never reruns the model.

## Dataset evaluation

Keep datasets outside this repository. Layout:

```
my-dataset/
  original/    genuine photographs
  synthetic/   fully AI-generated photographs
  edited/      genuine photographs with AI-manipulated regions
  benign/      conventionally edited or recompressed photographs
  masks/       optional ground-truth masks for edited/ (same file stem, any value > 0 = manipulated)
  labels.csv   optional: filename,manipulation_type (e.g. edited/x.jpg,inpaint-added-dent)
```

Missing folders are skipped. Run it from the **Dataset** tab, or from the command line:

```bash
.venv/bin/python -m evaluation.run --dataset ~/path/to/my-dataset --source public --out results.csv
```

- Use `--source public` for test images (no permission needed) and `--source customer` for customer photographs, which needs both the model-licence and customer-data permissions.
- **Output:** a per-image CSV, plus a summary CSV with these tables:
  - **comparisons:** AUC and accuracy at 0.5 for AI vs genuine, overall and per category pair;
  - **by_category**;
  - **by_manipulation_type**;
  - **by_area:** edited images grouped by ground-truth manipulated area (<1%, 1–5%, 5–20%, >20%).

  Each group reports score summaries, the detection rate, AUC against the genuine images, localisation F1/IoU, mean time and peak memory.

The scores are **uncalibrated** for car damage photos: both models were trained on general benchmarks.

## Permissions

Test images (data source *public*) need no permission. Customer photographs (data source *customer*) are processed only when both gates are open. Copy `permissions.example.toml` to `permissions.toml`. That file is gitignored and edited only by the person responsible.

| Gate | Set when |
|------|----------|
| `[model_licence]` | both author groups (PROBE; DinoLizer, including the GRIP-UNINA code) have confirmed usage permission |
| `[customer_data]` | processing customer photographs with these models is approved |

A gate is open only with `confirmed = true` and a date. The data-source choice applies to the Single image, Batch and Dataset tabs and to `evaluation.run`. A draft permission request to the authors is kept outside this repository.

## Benchmark and FP16

```bash
.venv/bin/python -m forensics.smoke --images ~/claim-forensics-data/public/real --device both
.venv/bin/python -m forensics.smoke --images ~/claim-forensics-data/public/fake --validate-fp16
```

The benchmark prints load time and memory, per-image time, peak memory, and the MPS-vs-CPU difference. FP16 validation compares FP16 with FP32 on at least 8 images. FP16 can be selected only if the validation passed for the exact checkpoints.

## Validation images

```bash
.venv/bin/python scripts/fetch_validation_images.py
```

- **Destination:** `~/claim-forensics-data/public/`, outside the repository.
- **Genuine photos** (`real/`): CC-licensed damaged-car photographs from Wikimedia Commons, listed with author and licence in [`validation_sources.csv`](validation_sources.csv). Each file is SHA-1-verified, and attribution is written to `ATTRIBUTION.csv`. Wikimedia may rate-limit downloads; run the script again later and it fetches only the missing files.
- **AI-generated examples** (`fake/`): copied from the DinoLizer repository's `image_examples/`.

## Benchmark datasets

```bash
.venv/bin/python scripts/download_datasets.py --dry-run     # list the 26 files, download nothing
.venv/bin/python scripts/download_datasets.py               # download, extract, write labels.csv
```

The public test sets named in the Smaug-AI-Image-Detector model card, downloaded in this order from Hugging Face, each pinned to a dataset revision and checked against its size:

| Benchmark | Dataset | Files | Size | Licence |
|---|---|---|---|---|
| OpenFake Core | `ComplexDataLab/OpenFake` | `core/test-00000-of-00013.parquet` | 5.14 GB | CC BY-NC 4.0 |
| OpenFake Reddit | `ComplexDataLab/OpenFake` | `reddit/test-00000-of-00005.parquet` | 4.85 GB | CC BY-NC 4.0 |
| CommunityForensics | `OwensLab/CommunityForensics-Eval` | 24 of the 413 `CompEval` files (listed in the script) | 4.84 GB | CC BY-NC-SA 4.0 |

- **Folders** (in the repository, gitignored): `datasets/<benchmark>/` holds the parquet files, `images/<benchmark>/` the extracted images (original bytes, not re-encoded), and `labels.csv` one row per image (`benchmark, file, label, label_raw, generator, source_parquet, row`; `label` is `real` or `ai`). Use `--root DIR` to put them elsewhere. Expect about 15 GB of downloads and roughly as much again for the images.
- **Resumable:** a second run skips files and images that are already there and rebuilds `labels.csv`. `--only core|reddit|cf` runs one benchmark, `--download-only` skips extraction.
- **CommunityForensics selection:** the original list of 24 files was not kept, so the script fixes a new one, chosen by a documented rule from the parquet footers only (`--select-cf` repeats it). It has 8 real and 16 AI files covering all 21 generators: 3,017 images (1,005 real, 2,012 AI), including one file of high-resolution real camera photos.
- **Licences:** non-commercial use only. This data is for internal research and evaluation; it is never shared with customers or used in a product.

## Evaluating on the benchmarks

After `scripts/download_datasets.py` has run, evaluate the detectors on the benchmarks:

```bash
.venv/bin/python -m evaluation.benchmark --dry-run              # selection and estimated duration
.venv/bin/python -m evaluation.benchmark                        # all benchmarks, both models
.venv/bin/python -m evaluation.benchmark --reddit --models probe --limit 500
.venv/bin/python -m evaluation.benchmark --resume results/benchmark-20261223T120000Z
```

- **Datasets:** `--core`, `--reddit`, `--cf`; without any of them, all three run. `--limit N --seed S` takes a reproducible sample of N images per benchmark with the same real/AI ratio.
- **Models:** `--models probe,dinolizer` (default both). PROBE runs over all selected images first, then DinoLizer.
  - PROBE gets five image scores from the same tiles, each with its own full set of metrics:
    - `mean`: the upstream `P(AI-generated)`, the sigmoid of the mean regular-tile logit. This is also the `score` / `prediction` column.
    - `max_regular`: the highest probability of a regular 336 px tile (the upstream grid).
    - `max_all`: the highest probability over the regular and the edge tiles, as the app's "Highest local AI probability". Edge tiles cover the right and bottom strips the regular grid drops; they never count in the mean.
    - `weighted`: the pixel-weighted score over all tiles, as the app's "Pixel-weighted score (whole image)".
    - `avg_prob_weighted`: the pixel-weighted average tile probability.

    `weighted` and `avg_prob_weighted` are our construction; PROBE was trained and evaluated with `mean`.
  - The DinoLizer score (`max`) is its highest local AI probability, a proxy, because DinoLizer is a localisation model.
- **Other options:** `--threshold` (default 0.5, upstream's), `--device`, `--dtype` and the batch sizes, as in the app.
- **Duration:** time grows with image size, because both models analyse the full resolution. A small measurement on a MacBook Air (MPS, 5 images per benchmark) gave a median of 1.4 s per image for PROBE (mean 2.3 s) and 4.9 s for DinoLizer (mean 12 s, up to 85 s for a high-resolution photo). With edge tiles, a run of 501 images (167 per benchmark) took 5.0 s per image for PROBE on average (3.3 s on Core and CF, 8.5 s on Reddit), 43 minutes in total. That extrapolates to roughly 1 day for PROBE and 2 days for DinoLizer on all 17,257 images. `--dry-run` times up to 10 images per benchmark and estimates each benchmark separately. Use `--limit` for quick runs, and `--resume` after an interruption: images already scored are skipped, and changed parameters are refused.
- **Output** in `results/benchmark-<UTC>/` (gitignored):
  - `results.json`:
    - metrics per model, per benchmark and over all selected benchmarks;
    - the parameters and the command;
    - model checkpoints with SHA-256 and upstream commits;
    - dataset repos, revisions, parquet files, and counts per label and image format;
    - environment, git commit and timing.
  - `metrics.csv`: the same metrics as a flat table, one row per model, score (`aggregation`) and benchmark.
  - `predictions.csv`: one row per image and model: score, prediction, error and time. PROBE rows also have the tile counts (`n_tiles_regular`, `n_tiles_edge`), `coverage_pct` (share of pixels inside a tile) and `score_` / `prediction_` columns for each of the five scores.
  - `tiles.csv` (PROBE): one row per tile: file, label, generator, tile index, kind (`regular`, `right`, `bottom`, `corner`), pixel box, logit, probability and weight. Regular tiles come first in upstream order, then the edge tiles. Boxes are in the pixels PROBE tiles; for an image smaller than a tile (`padded` = 1) that is the repeated image. It grows with image size: a 130 MP photo alone gives about 1,100 rows.

  Runs written before the tile scores (no `tiles.csv`, no `score_` columns) cannot be resumed; start a new `--out`.
- **Metrics:**
  - counts and the confusion matrix;
  - accuracy, precision, recall, F1, specificity, false positive and false negative rate, balanced accuracy and MCC at the threshold;
  - ROC AUC and average precision;
  - recall at 1% and 5% false positive rate;
  - the F1-optimal threshold (reported only, never applied);
  - Brier score and mean score per class;
  - recall per generator and false positive rate per real source;
  - mean and p95 time and peak memory;
  - mean PROBE coverage.

  A metric that is undefined for a slice (for example AUC with one class) is `null`.
- **Decoding:** images are decoded to RGB pixels; metadata (such as C2PA manifests) is never used. TIFF, WebP and GIF (first frame) are decoded for the benchmark only; the app still accepts JPEG and PNG. Images that fail are recorded with their error and excluded from the metrics.
- The benchmark licences are non-commercial: results are for internal research and evaluation only.

## Tests

```bash
.venv/bin/python -m pytest              # unit tests: stand-in models, no weights, no network
.venv/bin/python -m pytest -m weights   # needs the downloaded weights
```

The `weights` suite checks the adapters against the unmodified upstream code: PROBE scores within 1e-3, and DinoLizer binary masks with IoU ≥ 0.99. It also checks MPS against CPU. All of it runs with outbound network connections blocked.

Before changing DinoLizer post-processing, record its probability maps as a baseline, then check that they stay bit-identical. Use the same thread count both times:

```bash
OMP_NUM_THREADS=4 .venv/bin/python scripts/record_dinolizer_baseline.py   # on the code before the change
OMP_NUM_THREADS=4 .venv/bin/python scripts/record_probe_baseline.py       # same for PROBE scores
OMP_NUM_THREADS=4 .venv/bin/python -m pytest -m weights tests/test_baseline_dinolizer.py tests/test_baseline_probe.py
```

## How the upstream models are used

The upstream code is not copied or modified. The adapters in `forensics/` import the upstream model classes from `third_party/`. They re-implement only the per-image inference path, keeping the original methods. Every deviation (device, precision, batching, offline loading) and every compatibility issue is listed in [docs/upstream-changes.md](docs/upstream-changes.md).

## Project layout

```
app.py                     Streamlit entry point
install.sh / run.sh        one-time install / offline start
forensics/                 adapters, gates, runtime, batch, overlay, UI, notebook helpers, smoke benchmark
notebooks/runtool.ipynb    notebook run tool (committed without outputs)
evaluation/                dataset scan, metrics, CLI
scripts/                   setup_models.py, fetch_validation_images.py, record_*_baseline.py,
                           measure_probe_tiles.py
tests/                     unit tests and weight-gated parity tests
docs/upstream-changes.md   deviations, compatibility notes, licensing status
```
