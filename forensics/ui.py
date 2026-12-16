"""Streamlit UI. app.py calls render() with the real detector factory."""
from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Callable

import streamlit as st

from forensics import gates, overlay, runtime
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


def sidebar() -> tuple[Settings, Path | None]:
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
    return settings, folder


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


def single_tab(factory: Factory, settings: Settings, save_folder: Path | None) -> None:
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
    if st.button("Run", key="single_run", type="primary"):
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


def render(factory: Factory) -> None:
    st.set_page_config(page_title="Claim image forensics", layout="wide")
    st.title("Claim image forensics")
    st.caption("Local PoC · PROBE-DINOv2 + DinoLizer · all processing on this machine, no uploads stored.")
    settings, save_folder = sidebar()
    (single,) = st.tabs(["Single image"])
    with single:
        single_tab(factory, settings, save_folder)
