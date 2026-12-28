"""Streamlit UI. app.py calls render() with the real detector factory."""
from __future__ import annotations

import dataclasses
import threading
from pathlib import Path
from typing import Callable

import pandas as pd
import streamlit as st

from forensics import batch, gates, overlay, regions, runtime, tiles
from forensics.images import UnsupportedImage, load_image
from forensics.registry import MODEL_KEYS, MODEL_NAMES, Loaded, Settings
from forensics.results import DinolizerResult, ProbeResult, Region

Factory = Callable[[str, Settings], Loaded]
CHOICES = {"PROBE-DINOv2": ("probe",), "DinoLizer": ("dinolizer",), "Both (sequential)": MODEL_KEYS}


class ModelCache:
    """At most one loaded model per (factory, model key), shared by all sessions.

    A model loaded with other settings is dropped and its memory freed before
    the new one loads, so a settings change never holds two copies. That
    matters on a GPU with little memory: st.cache_resource kept every settings
    combination loaded.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._slots: dict[tuple[str, str], tuple[Settings, Loaded]] = {}

    def __call__(self, factory_id: str, key: str, settings: Settings, factory: Factory) -> Loaded:
        with self._lock:
            slot = self._slots.get((factory_id, key))
            if slot is not None and slot[0] == settings:
                return slot[1]
            if slot is not None:
                del self._slots[(factory_id, key)], slot
                runtime.free_memory()
            with st.spinner("Loading model…"):
                loaded = factory(key, settings)
            self._slots[(factory_id, key)] = (dataclasses.replace(settings), loaded)
            return loaded

    def clear(self) -> None:
        with self._lock:
            self._slots.clear()
        runtime.free_memory()


_load = ModelCache()


def _detector(factory: Factory, key: str, settings: Settings):
    factory_id = f"{factory.__module__}.{factory.__qualname__}"
    return _load(factory_id, key, settings, factory).detector


SOURCES = {"Test images (public)": "public", "Customer photos": "customer"}


def sidebar() -> tuple[Settings, Path | None, str]:
    sb = st.sidebar
    sb.header("Settings")
    devices = runtime.available_devices()
    default = runtime.select_device()
    device = sb.selectbox("Device", devices, index=devices.index(default) if default in devices else 0,
                          help="MPS = Apple GPU, CUDA = NVIDIA GPU; CPU is the fallback.")
    dtype = sb.selectbox("Precision", ["fp32", "fp16"],
                         help="FP16 is used only after a passed FP16 validation; otherwise FP32.")
    image_bs = sb.number_input("Image batch size", min_value=1, max_value=64, value=4)
    probe_bs = sb.number_input("PROBE patch batch size", min_value=1, max_value=128, value=8)
    dino_bs = sb.number_input("DinoLizer window batch size", min_value=1, max_value=128, value=4)
    sb.subheader("Data")
    source = SOURCES[sb.radio("Data source", list(SOURCES), key="source",
                              help="Customer photos need the model-licence and customer-data permissions.")]
    sb.subheader("Permissions")
    for name, label in ((gates.MODEL_LICENCE, "Model licence"), (gates.CUSTOMER_DATA, "Customer data")):
        gate = gates.read_gate(name)
        (sb.success if gate.confirmed else sb.warning)(f"{label}: {gate.status}")
    sb.subheader("Storage")
    save = sb.checkbox("Save heatmaps to disk", value=False,
                       help="Off by default: nothing is written to disk. Photos themselves are never saved.")
    folder = None
    if save:
        folder = Path(sb.text_input("Heatmap folder", str(Path.home() / "claim-forensics-data" / "heatmaps")))
    settings = Settings(device=device, dtype=dtype, image_batch_size=int(image_bs),
                        probe_patch_batch_size=int(probe_bs), dinolizer_window_batch_size=int(dino_bs))
    return settings, folder, source


def model_status(factory: Factory, settings: Settings, keys) -> dict:
    detectors = {}
    for key in keys:
        detector = _detector(factory, key, settings)
        if detector.available:
            detectors[key] = detector
        else:
            st.error(f"{MODEL_NAMES[key]} unavailable: {detector.unavailable_reason}")
    return detectors


def save_heatmap(folder: Path, stem: str, result: DinolizerResult) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    overlay.heatmap_png(result.heatmap).save(folder / f"{stem}_dinolizer_heatmap.png")


def run_info(result) -> str:
    r = result.run
    return f"{r.time_s:.2f} s · {r.device} · {r.dtype} · peak {r.peak_mem_mb:.0f} MB ({r.mem_source})"


def show_probe_view(base, original_size: tuple[int, int], result: ProbeResult, key: str) -> None:
    """The same PROBE view for single images and batch items (base = photo or preview)."""
    st.subheader("PROBE-DINOv2: AI-generated score")
    st.metric("P(AI-generated)", f"{result.score:.3f}",
              help="Upstream score: sigmoid of the mean tile logit; threshold 0.5.")
    st.progress(min(max(result.score, 0.0), 1.0))
    st.write(f"Label at 0.5: **{result.label}** · {result.n_patches} tiles of "
             f"{result.tile_size}×{result.tile_size} px")
    st.caption(run_info(result))
    cols = st.columns(4)
    cols[0].metric("Highest local AI probability", f"{result.max_local_score:.3f}",
                   help="Sigmoid of the highest logit over all tiles, regular and edge. The upstream "
                        "score averages the regular tiles, which can hide one suspicious tile.")
    cols[1].metric("Tiles > 0.5", f"{result.tiles_over_05} / {len(result.tile_logits) + len(result.edge_logits)}",
                   help=f"Regular {result.tiles_over_05_regular} / {len(result.tile_logits)}, "
                        f"edge {result.tiles_over_05_edge} / {len(result.edge_logits)}.")
    cols[2].metric("Coverage", pct(result.coverage_pct),
                   help="Share of the image inside at least one tile (regular or edge).")
    cols[3].metric("Outside upstream score", pct(result.unanalysed_pct),
                   help="Share of the image outside every regular tile: upstream drops it, so the "
                        "P(AI-generated) score ignores it. Edge tiles analyse it.")
    cols = st.columns(2)
    cols[0].metric("Pixel-weighted score (whole image)", f"{result.weighted_score:.3f}",
                   help="The upstream score extended to every pixel: sigmoid of the mean logit over all "
                        "tiles, edge tiles weighted by the new pixels they add. Tracked for research; the "
                        "label uses P(AI-generated).")
    cols[1].metric("Average tile probability (pixel-weighted, incl. edge tiles)",
                   f"{result.average_tile_probability:.3f}",
                   help="Mean of the tile probabilities, each tile weighted by the new pixels it adds. "
                        "Information only, not a detection score.")
    st.caption("Tile scores and edge tiles are our addition, not upstream, and not yet validated as a "
               "localisation signal: an indicator for further investigation, not proof.")
    if result.padded:
        st.info("This image is smaller than 336 px on at least one side. PROBE repeats it to fill its tiles, "
                "so the tiles contain repeated copies of the photo and no tile map is shown.")
    else:
        opacity = st.slider("Tile opacity (%)", 0, 100, 50, key=f"{key}_probe_opacity") / 100
        show_outside = st.toggle("Show area outside the upstream score", value=False, key=f"{key}_probe_outside")
        st.altair_chart(tiles.tile_chart(base, original_size, result, opacity, show_outside), width="content",
                        key=f"{key}_probe_chart")
        st.caption("Where tiles overlap, the map shows the highest probability. Solid lines are regular tiles, "
                   "dashed lines edge tiles. Hover over the map for the value and every covering tile. Legend "
                   "colours are shown at full strength; on the photo, lower probabilities are drawn more "
                   "transparently.")
        st.caption(tiles.unanalysed_caption(result))
    with st.expander(f"All {len(result.tile_logits) + len(result.edge_logits)} tiles "
                     f"({len(result.tile_logits)} regular, {len(result.edge_logits)} edge)"):
        st.dataframe(pd.DataFrame(tiles.tile_table(result)), hide_index=True, key=f"{key}_probe_tiles")


def pct(value: float) -> str:
    """Percentage that stays readable for very small regions."""
    if value == 0:
        return "0%"
    return f"{value:.2g}%" if value < 0.01 else f"{value:.2f}%"


def show_dinolizer_metrics(result: DinolizerResult) -> None:
    """Scores from the full-resolution heatmap and mask (never from display copies)."""
    st.metric("Highest local AI probability", f"{result.max_score:.3f}",
              help="Maximum of the full-resolution DinoLizer probability map.")
    st.caption("An indicator for further investigation, not proof: a single false-positive pixel can "
               "produce a high value. Check the regions below.")
    cols = st.columns(5)
    cols[0].metric("Regions", f"{result.n_regions}", help="Separate areas with probability > 0.5 (8-connected).")
    cols[1].metric("Largest region", pct(result.largest_region_pct), help="Share of the image.")
    cols[2].metric("Area > 0.5", pct(result.area_pct), help="Share of pixels above the upstream threshold.")
    cols[3].metric("Area > 0.9", pct(result.area_pct_090), help="Share of pixels above 0.9.")
    cols[4].metric("Top-0.1% mean", f"{result.top01pct_mean:.3f}",
                   help="Mean probability of the 0.1% highest pixels (secondary diagnostic).")


SORT_LABELS = {"Peak probability": "peak", "Area": "area"}


def show_regions(found: list[Region], crop_lookup: Callable[[list[Region]], dict],
                 kind: str, opacity: float, key: str) -> None:
    """Zoomed crops (highest-peak region always included) and a table of every region."""
    st.subheader("Regions")
    if not found:
        st.caption("No region with probability > 0.5.")
        return
    by = SORT_LABELS[st.radio("Sort regions by", list(SORT_LABELS), horizontal=True, key=f"{key}_sort")]
    selection = regions.crop_selection(found, by)
    crops = crop_lookup(selection)
    for rank, region in enumerate(selection, 1):
        crop = crops[region]
        cols = st.columns(2)
        cols[0].image(crop.image, caption=f"#{rank} original · {crop.caption}", width="stretch")
        cols[1].image(crop.render(kind, opacity), caption=f"#{rank} highlighted · {crop.caption}", width="stretch")
    with st.expander(f"All {len(found)} regions"):
        st.dataframe(pd.DataFrame(regions.region_table(found, by)), hide_index=True, key=f"{key}_regions")


def show_dinolizer_view(base, heatmap, mask, result: DinolizerResult,
                        crop_lookup: Callable[[list[Region]], dict], key: str) -> None:
    """The same DinoLizer view for single images and batch items."""
    show_dinolizer_metrics(result)
    kind = st.radio("Overlay", ["heatmap", "mask"], horizontal=True, key=f"{key}_kind",
                    help="Heatmap = class-2 probability, more opaque where higher; "
                         "mask = probability > 0.5 (upstream output), outlined.")
    opacity = st.slider("Opacity (%)", 0, 100, 50, key=f"{key}_opacity") / 100
    st.image(overlay.overlay(base, heatmap, mask, kind, opacity), width="stretch")
    st.caption(f"{result.n_windows} windows · {run_info(result)}")
    show_regions(result.regions, crop_lookup, kind, opacity, key)


def show_dinolizer(image, result: DinolizerResult, key: str) -> None:
    st.subheader("DinoLizer: manipulation localisation")

    def crop_lookup(selection):
        return {c.region: c for c in regions.make_crops(image, result.heatmap, result.mask, selection)}

    show_dinolizer_view(image, result.heatmap, result.mask, result, crop_lookup, key)


def allowed(source: str) -> bool:
    try:
        gates.require_for_source(source)
        return True
    except gates.GateClosed as exc:
        st.error(str(exc))
        return False


def single_tab(factory: Factory, settings: Settings, save_folder: Path | None, source: str) -> None:
    upload = st.file_uploader("Photo (JPEG or PNG)", type=["jpg", "jpeg", "png"], key="single_upload")
    choice = st.radio("Model", list(CHOICES), horizontal=True, key="single_choice")
    if upload is None:
        return
    try:
        image = load_image(upload.getvalue())
    except UnsupportedImage as exc:
        st.error(str(exc))
        return
    st.image(image, caption=f"{upload.name} · {image.size[0]}×{image.size[1]}", width="stretch")

    results = st.session_state.setdefault("single_results", {})
    run_key = (upload.file_id, dataclasses.astuple(settings))
    if st.button("Run", key="single_run", type="primary") and allowed(source):
        detectors = model_status(factory, settings, CHOICES[choice])
        for key, detector in detectors.items():
            with st.spinner(f"Running {MODEL_NAMES[key]}…"):
                results[(run_key, key)] = detector.predict(image)
            if save_folder is not None and key == "dinolizer":
                save_heatmap(save_folder, Path(upload.name).stem, results[(run_key, key)])
    for key in CHOICES[choice]:
        result = results.get((run_key, key))
        if isinstance(result, ProbeResult):
            show_probe_view(image, image.size, result, "single")
        elif isinstance(result, DinolizerResult):
            show_dinolizer(image, result, "single")


def show_batch_detail(items: list[batch.BatchItem]) -> None:
    viewable = [i for i in items if i.preview is not None]
    if not viewable:
        return
    st.subheader("Detail")
    name = st.selectbox("Image", [i.filename for i in viewable], key="batch_detail")
    item = next(i for i in viewable if i.filename == name)
    st.image(item.preview, caption=f"{item.filename} · {item.width}×{item.height}", width="stretch")
    if item.probe is not None:
        show_probe_view(item.preview, (item.width, item.height), item.probe, "batch")
    if item.dinolizer is not None and item.preview_heatmap is not None:
        st.subheader("DinoLizer: manipulation localisation")
        show_dinolizer_view(item.preview, item.preview_heatmap.astype("float32"), item.preview_mask,
                            item.dinolizer, lambda selection: item.preview_crops, "batch")


def batch_tab(factory: Factory, settings: Settings, save_folder: Path | None, source: str) -> None:
    uploads = st.file_uploader("Photos (JPEG or PNG)", type=["jpg", "jpeg", "png"],
                               accept_multiple_files=True, key="batch_upload")
    choice = st.radio("Model", list(CHOICES), horizontal=True, key="batch_choice", index=2)
    st.caption(f"Images are processed in chunks of {settings.image_batch_size} (sidebar).")
    if not uploads:
        return
    run_key = (tuple(u.file_id for u in uploads), choice, dataclasses.astuple(settings))
    if st.button(f"Run batch ({len(uploads)} images)", key="batch_run", type="primary") and allowed(source):
        detectors = model_status(factory, settings, CHOICES[choice])
        if detectors:
            bar = st.progress(0.0, text="Starting…")
            items = batch.process([(u.name, u.getvalue()) for u in uploads], detectors,
                                  settings.image_batch_size,
                                  on_progress=lambda done, total: bar.progress(done / total, f"{done}/{total}"))
            if save_folder is not None:
                for item in items:
                    if item.preview_heatmap is not None:
                        save_folder.mkdir(parents=True, exist_ok=True)
                        overlay.heatmap_png(item.preview_heatmap.astype("float32")).save(
                            save_folder / f"{Path(item.filename).stem}_dinolizer_heatmap.png")
            st.session_state["batch"] = (run_key, items)
    stored = st.session_state.get("batch")
    if not stored or stored[0] != run_key:
        return
    items = stored[1]
    rows = [batch.row(i) for i in items]
    failed = sum(1 for r in rows if r["error"])
    st.write(f"**{len(rows)}** images processed" + (f", **{failed}** with errors" if failed else ""))
    st.dataframe(pd.DataFrame(rows).replace("", None), hide_index=True)
    st.download_button("Download CSV", batch.to_csv(rows), file_name="forensics_results.csv",
                       mime="text/csv", key="batch_csv")
    show_batch_detail(items)


def dataset_tab(factory: Factory, settings: Settings, source: str) -> None:
    from evaluation import metrics
    from evaluation.dataset import scan
    from evaluation.run import evaluate, summary_csv

    st.write("Local folder with `original/`, `synthetic/`, `edited/`, `benign/` and optional `masks/` "
             "and `labels.csv`. Images are read in place; nothing is copied.")
    path = st.text_input("Dataset folder", key="dataset_path")
    st.caption(f"Data source: **{source}** (sidebar).")
    choice = st.radio("Model", list(CHOICES), horizontal=True, key="dataset_choice", index=2)
    if not path or not st.button("Evaluate dataset", key="dataset_run", type="primary"):
        stored = st.session_state.get("dataset")
        if stored and stored[0] == (path, source, choice):
            show_dataset(stored[1], stored[2], summary_csv)
        return
    try:
        gates.require_for_source(source)
        dataset = scan(Path(path))
    except (gates.GateClosed, FileNotFoundError, ValueError) as exc:
        st.error(str(exc))
        return
    for name in dataset.missing:
        st.info(f"No `{name}/` folder: skipped.")
    for note in dataset.notes:
        st.info(note)
    if not dataset.entries:
        st.warning("No JPEG/PNG images found.")
        return
    detectors = model_status(factory, settings, CHOICES[choice])
    if not detectors:
        return
    bar = st.progress(0.0, text="Starting…")
    per_image = evaluate(dataset, detectors, source, settings.image_batch_size,
                         on_progress=lambda d, t: bar.progress(d / t, f"{d}/{t}"))
    tables = metrics.summarise(per_image)
    st.session_state["dataset"] = ((path, source, choice), per_image, tables)
    show_dataset(per_image, tables, summary_csv)


def show_dataset(per_image, tables, summary_csv) -> None:
    st.write(f"**{len(per_image)}** images evaluated")
    titles = {"comparisons": "AI vs genuine (AUC, accuracy at 0.5)", "by_category": "By category",
              "by_manipulation_type": "By manipulation type", "by_area": "Edited images by manipulated area"}
    for name, table in tables.items():
        if not table.empty:
            st.subheader(titles[name])
            st.dataframe(table, hide_index=True)
    cols = st.columns(2)
    cols[0].download_button("Per-image CSV", batch.to_csv(per_image.to_dict("records")),
                            file_name="dataset_results.csv", mime="text/csv", key="dataset_csv")
    cols[1].download_button("Summary CSV", summary_csv(tables), file_name="dataset_summary.csv",
                            mime="text/csv", key="dataset_summary_csv")


def render(factory: Factory) -> None:
    st.set_page_config(page_title="Claim image forensics", layout="wide")
    st.title("Claim image forensics")
    st.caption("Local PoC · PROBE-DINOv2 + DinoLizer · all processing on this machine, no uploads stored.")
    settings, save_folder, source = sidebar()
    single, multi, dataset = st.tabs(["Single image", "Batch", "Dataset"])
    with single:
        single_tab(factory, settings, save_folder, source)
    with multi:
        batch_tab(factory, settings, save_folder, source)
    with dataset:
        dataset_tab(factory, settings, source)
