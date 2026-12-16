"""Streamlit UI. app.py calls render() with the real detector factory."""
from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Callable

import pandas as pd
import streamlit as st

from forensics import batch, gates, overlay, runtime
from forensics.images import UnsupportedImage, load_image
from forensics.registry import MODEL_KEYS, MODEL_NAMES, Loaded, Settings
from forensics.results import DinolizerResult, ProbeResult

Factory = Callable[[str, Settings], Loaded]
CHOICES = {"PROBE-DINOv2": ("probe",), "DinoLizer": ("dinolizer",), "Both (sequential)": MODEL_KEYS}


@st.cache_resource(show_spinner="Loading model…")
def _load(factory_id: str, key: str, settings: Settings, _factory: Factory) -> Loaded:
    return _factory(key, settings)


def _detector(factory: Factory, key: str, settings: Settings):
    factory_id = f"{factory.__module__}.{factory.__qualname__}"
    return _load(factory_id, key, settings, factory).detector


SOURCES = {"Test images (public)": "public", "Customer photos": "customer"}


def sidebar() -> tuple[Settings, Path | None, str]:
    import torch

    sb = st.sidebar
    sb.header("Settings")
    devices = ["mps", "cpu"] if torch.backends.mps.is_available() else ["cpu"]
    default = runtime.select_device()
    device = sb.selectbox("Device", devices, index=devices.index(default) if default in devices else 0,
                          help="MPS = Apple GPU; CPU is the fallback.")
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


def show_probe(result: ProbeResult) -> None:
    st.subheader("PROBE-DINOv2: AI-generated score")
    st.metric("P(AI-generated)", f"{result.score:.3f}", help="Sigmoid of the mean patch logit; threshold 0.5.")
    st.progress(min(max(result.score, 0.0), 1.0))
    st.write(f"Label at 0.5: **{result.label}** · {result.n_patches} patches")
    st.caption(run_info(result))


def show_dinolizer(image, result: DinolizerResult, key: str) -> None:
    st.subheader("DinoLizer: manipulation localisation")
    kind = st.radio("Overlay", ["heatmap", "mask"], horizontal=True, key=f"{key}_kind",
                    help="Heatmap = class-2 probability; mask = probability > 0.5 (upstream output).")
    opacity = st.slider("Opacity (%)", 0, 100, 50, key=f"{key}_opacity")
    st.image(overlay.overlay(image, result.heatmap, result.mask, kind, opacity / 100), width="stretch")
    cols = st.columns(3)
    cols[0].metric("Max", f"{result.max_score:.3f}")
    cols[1].metric("Mean", f"{result.mean_score:.3f}")
    cols[2].metric("Area > 0.5", f"{result.area_pct:.1f}%")
    st.caption(f"{result.n_windows} windows · {run_info(result)}")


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
            show_probe(result)
        elif isinstance(result, DinolizerResult):
            show_dinolizer(image, result, "single")


def show_batch_detail(items: list[batch.BatchItem]) -> None:
    viewable = [i for i in items if i.preview is not None]
    if not viewable:
        return
    st.subheader("Detail")
    name = st.selectbox("Image", [i.filename for i in viewable], key="batch_detail")
    item = next(i for i in viewable if i.filename == name)
    cols = st.columns(2)
    cols[0].image(item.preview, caption=f"{item.filename} · {item.width}×{item.height}", width="stretch")
    if item.preview_heatmap is not None:
        heat = item.preview_heatmap.astype("float32")
        kind = st.radio("Overlay", ["heatmap", "mask"], horizontal=True, key="batch_kind")
        opacity = st.slider("Opacity (%)", 0, 100, 50, key="batch_opacity")
        cols[1].image(overlay.overlay(item.preview, heat, (heat > 0.5).astype("uint8"), kind, opacity / 100),
                      caption="DinoLizer overlay", width="stretch")
    if item.probe is not None:
        st.write(f"PROBE score **{item.probe.score:.3f}** ({item.probe.label}) · {run_info(item.probe)}")
    if item.dinolizer is not None:
        st.write(f"DinoLizer max {item.dinolizer.max_score:.3f} · area {item.dinolizer.area_pct:.1f}% · "
                 f"{run_info(item.dinolizer)}")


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
