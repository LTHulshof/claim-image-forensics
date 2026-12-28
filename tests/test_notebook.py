"""forensics/notebook.py helpers and notebooks/runtool.ipynb, with stub detectors (no weights, no kernel)."""
import pandas as pd
import pytest

import stubs
from conftest import REPO
from forensics import gates, notebook, overlay, registry, regions, tiles


@pytest.fixture
def stub_models(monkeypatch):
    """registry.build returns the stub detectors; records which keys were built."""
    built = []

    def build(key, settings):
        built.append(key)
        return registry.Loaded({"probe": stubs.probe_stub, "dinolizer": stubs.dinolizer_stub}[key]())

    monkeypatch.setattr(registry, "build", build)
    return built


def _session(models=("probe", "dinolizer")):
    return notebook.Session.open("public", models, device="cpu", log=lambda *_: None)


# --- session -------------------------------------------------------------------

def test_closed_customer_gate_stops_before_any_model_loads(stub_models, permissions):
    with pytest.raises(gates.GateClosed):
        notebook.Session.open("customer", ["probe"], device="cpu", log=lambda *_: None)
    assert stub_models == []


def test_open_gates_allow_customer_source(stub_models, permissions):
    permissions(licence=True, customer=True)
    session = notebook.Session.open("customer", ["probe"], device="cpu", log=lambda *_: None)
    assert list(session.detectors) == ["probe"] and session.settings.device == "cpu"


def test_ensure_loads_only_missing_models(stub_models):
    session = _session(["probe"])
    session.ensure(["probe", "dinolizer"])
    session.ensure(["probe", "dinolizer"])
    assert stub_models == ["probe", "dinolizer"]
    session.close()
    assert session.detectors == {}
    with pytest.raises(RuntimeError, match="probe unavailable"):
        session.detector("probe")


def test_load_uses_the_apps_loader(tmp_path):
    path = tmp_path / "a.png"
    stubs.image(400, 300).save(path)
    image = notebook.load(path)
    assert image.mode == "RGB" and image.size == (400, 300)


# --- single image ----------------------------------------------------------------

def test_probe_report_matches_the_result_and_the_apps_table(stub_models):
    session = _session(["probe"])
    image = stubs.image(1008, 700, seed=3)
    metrics, picture, table = notebook.probe_report(session, image, opacity=0.4)
    result = stubs.probe_stub().predict(image)
    assert metrics["P(AI-generated)"] == round(result.score, 4) and metrics["Label at 0.5"] == result.label
    assert metrics["Highest local AI probability"] == round(result.max_local_score, 4)
    assert metrics["Pixel-weighted score (whole image)"] == round(result.weighted_score, 4)
    assert metrics["Average tile probability (pixel-weighted, incl. edge tiles)"] == round(
        result.average_tile_probability, 4)
    assert metrics["Tiles > 0.5"].endswith("/ 9") and metrics["Coverage"] == "100.00%"
    pd.testing.assert_frame_equal(table, pd.DataFrame(tiles.tile_table(result)))
    expected = tiles.tile_overlay(image, image.size, result, 0.4, False)
    assert picture.size == expected.size and picture.tobytes() == expected.tobytes()


def test_dinolizer_report_matches_the_result_and_the_apps_overlay(stub_models):
    session = _session(["dinolizer"])
    image = stubs.image(600, 520, bright_left=True)
    metrics, picture, table = notebook.dinolizer_report(session, image, kind="mask", opacity=0.3)
    result = stubs.dinolizer_stub().predict(image)
    assert metrics["Highest local AI probability"] == round(result.max_score, 4)
    assert metrics["Regions"] == result.n_regions
    expected = overlay.overlay(image, result.heatmap, result.mask, "mask", 0.3)
    assert picture.tobytes() == expected.tobytes()
    pd.testing.assert_frame_equal(table, pd.DataFrame(regions.region_table(result.regions, "peak")))


def test_requirements_pin_the_notebook_kernel():
    assert "ipykernel==7.4.0" in (REPO / "requirements.txt").read_text().splitlines()
