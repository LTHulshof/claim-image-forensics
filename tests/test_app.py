import io
import os
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import stubs

ENTRY = str(Path(__file__).with_name("app_stub_entry.py"))


def _png(**kw):
    buf = io.BytesIO()
    stubs.image(**kw).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
def app(tmp_path, monkeypatch, permissions):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FORENSICS_DEVICE", "cpu")
    stubs.PREDICT_CALLS["n"] = 0
    from forensics import ui
    ui._load.clear()
    at = AppTest.from_file(ENTRY, default_timeout=30)
    at.run()
    return at


def _upload_and_run(at, choice="Both (sequential)"):
    at.file_uploader(key="single_upload").set_value(("car.png", _png(bright_left=True), "image/png"))
    at.run()
    at.radio(key="single_choice").set_value(choice)
    at.run()
    at.button(key="single_run").click()
    at.run()


def test_single_run_with_customer_source_refused_without_gates(app):
    app.sidebar.radio(key="source").set_value("Customer photos").run()
    _upload_and_run(app, "PROBE-DINOv2")
    assert any("customer" in e.value.lower() or "permission" in e.value.lower() for e in app.error)
    assert stubs.PREDICT_CALLS["n"] == 0


def test_initial_page_shows_gates_and_no_errors(app):
    assert not app.exception
    warnings = " ".join(w.value for w in app.sidebar.warning)
    assert "Model licence: not confirmed" in warnings and "Customer data: not confirmed" in warnings


def test_both_models_render_score_overlay_and_run_info(app):
    _upload_and_run(app)
    assert not app.exception
    labels = [m.label for m in app.metric]
    assert "P(AI-generated)" in labels and "Highest local AI probability" in labels
    assert app.slider(key="single_opacity").value == 50
    captions = " ".join(c.value for c in app.caption)
    assert "cpu" in captions and "fp32" in captions and "peak" in captions
    assert stubs.PREDICT_CALLS["n"] == 2


def test_opacity_and_overlay_changes_do_not_rerun_inference(app):
    _upload_and_run(app, "DinoLizer")
    calls = stubs.PREDICT_CALLS["n"]
    app.slider(key="single_opacity").set_value(80).run()
    app.radio(key="single_kind").set_value("mask").run()
    assert not app.exception
    assert stubs.PREDICT_CALLS["n"] == calls == 1


def test_unavailable_model_shows_reason_and_no_score(tmp_path, monkeypatch, permissions):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("STUB_MODE", "unavailable")
    from forensics import ui
    ui._load.clear()
    at = AppTest.from_file(ENTRY, default_timeout=30)
    at.run()
    _upload_and_run(at, "PROBE-DINOv2")
    assert not at.exception
    assert any("unavailable" in e.value for e in at.error)
    assert "P(AI-generated)" not in [m.label for m in at.metric]


def test_nothing_written_to_disk_by_default(app, tmp_path):
    _upload_and_run(app)
    assert list(tmp_path.iterdir()) == [tmp_path / "permissions.toml"]


def test_corrupt_upload_shows_error(app):
    app.file_uploader(key="single_upload").set_value(("bad.png", b"garbage", "image/png"))
    app.run()
    assert not app.exception
    assert any("cannot decode" in e.value for e in app.error)


def test_batch_tab_ten_images_table_csv_and_detail(app):
    files = [(f"img{i}.png", _png(seed=i), "image/png") for i in range(9)] + [("bad.png", b"garbage", "image/png")]
    app.file_uploader(key="batch_upload").set_value(files)
    app.run()
    app.button(key="batch_run").click()
    app.run()
    assert not app.exception
    df = app.dataframe[0].value
    assert len(df) == 10
    assert df.iloc[9]["error"].startswith("cannot decode")
    assert stubs.PREDICT_CALLS["n"] == 18  # 9 decodable images x 2 models
    assert app.selectbox(key="batch_detail").value == "img0.png"
    app.slider(key="batch_opacity").set_value(20).run()
    assert stubs.PREDICT_CALLS["n"] == 18


def test_customer_source_refused_while_gates_closed(app, dataset_tree):
    app.sidebar.radio(key="source").set_value("Customer photos").run()
    app.text_input(key="dataset_path").input(str(dataset_tree)).run()
    app.button(key="dataset_run").click().run()
    assert not app.exception
    assert any("permission" in e.value.lower() for e in app.error)
    assert stubs.PREDICT_CALLS["n"] == 0


def test_dataset_tab_public_run_shows_tables(app, dataset_tree, permissions):
    app.text_input(key="dataset_path").input(str(dataset_tree)).run()
    app.button(key="dataset_run").click().run()
    assert not app.exception
    subheaders = [s.value for s in app.subheader]
    assert "By category" in subheaders and "Edited images by manipulated area" in subheaders
    assert stubs.PREDICT_CALLS["n"] == 16


DINOLIZER_METRICS = ["Highest local AI probability", "Regions", "Largest region", "Area > 0.5", "Area > 0.9",
                     "Top-0.1% mean"]


def _image_captions(at):
    return [img.proto.imgs[0].caption for img in at.get("image")]


def test_single_view_shows_full_resolution_metrics_regions_and_crops(app):
    _upload_and_run(app, "DinoLizer")
    assert not app.exception
    labels = [m.label for m in app.metric]
    assert labels == DINOLIZER_METRICS and "Mean" not in labels and "Max" not in labels
    assert "not proof" in " ".join(c.value for c in app.caption)
    assert app.radio(key="single_sort").value == "Peak probability"
    captions = _image_captions(app)
    assert any(c.startswith("#1 original · peak ") for c in captions)
    assert any(c.startswith("#1 highlighted · peak ") for c in captions)
    assert app.metric[1].value == "1"
    assert len(app.dataframe[0].value) == 1  # every region in the table


def test_region_sort_and_overlay_changes_do_not_rerun_inference(app):
    _upload_and_run(app, "DinoLizer")
    app.radio(key="single_sort").set_value("Area").run()
    app.radio(key="single_kind").set_value("mask").run()
    app.slider(key="single_opacity").set_value(10).run()
    assert not app.exception
    assert stubs.PREDICT_CALLS["n"] == 1
    assert any(c.startswith("#1 highlighted") for c in _image_captions(app))


def test_batch_detail_matches_single_view(app):
    app.file_uploader(key="batch_upload").set_value([("car.png", _png(bright_left=True), "image/png")])
    app.run()
    app.radio(key="batch_choice").set_value("DinoLizer").run()
    app.button(key="batch_run").click()
    app.run()
    assert not app.exception
    assert [m.label for m in app.metric] == DINOLIZER_METRICS
    batch_values = [m.value for m in app.metric]
    df = app.dataframe[0].value
    assert df.iloc[0]["dinolizer_regions"] == 1 and "dinolizer_top01pct_mean" in df.columns
    app.radio(key="batch_sort").set_value("Area").run()
    app.radio(key="batch_kind").set_value("mask").run()
    assert not app.exception and stubs.PREDICT_CALLS["n"] == 1
    assert any(c.startswith("#1 highlighted · peak ") for c in _image_captions(app))

    _upload_and_run(app, "DinoLizer")  # same image in the single view (rendered before the batch tab)
    values = [m.value for m in app.metric]
    assert values[:6] == values[6:] == batch_values


# --- PROBE tile map (probe-tiles) --------------------------------------------

PROBE_METRICS = ["P(AI-generated)", "Highest local AI probability", "Tiles > 0.5", "Coverage",
                 "Outside upstream score", "Pixel-weighted score (whole image)",
                 "Average tile probability (pixel-weighted, incl. edge tiles)"]


def _run_probe(at, png):
    at.file_uploader(key="single_upload").set_value(("car.png", png, "image/png"))
    at.run()
    at.radio(key="single_choice").set_value("PROBE-DINOv2")
    at.run()
    at.button(key="single_run").click()
    at.run()


def test_single_probe_view_shows_tile_map_metrics_and_table(app):
    _run_probe(app, _png(w=1008, h=700))
    assert not app.exception
    assert [m.label for m in app.metric] == PROBE_METRICS
    values = {m.label: m.value for m in app.metric}
    assert values["Tiles > 0.5"].endswith("/ 9") and values["Coverage"] == "100.00%"
    assert values["Outside upstream score"] == "4.00%"
    helps = {m.label: m.help for m in app.metric}
    assert "label uses P(AI-generated)" in helps["Pixel-weighted score (whole image)"]
    assert "not a detection score" in helps["Average tile probability (pixel-weighted, incl. edge tiles)"]
    assert 0 <= float(values["Pixel-weighted score (whole image)"]) <= 1
    captions = " ".join(c.value for c in app.caption)
    assert "our addition, not upstream" in captions
    assert "bottom 28 px outside the upstream score (4.0% of the image), analysed by edge tiles." in captions
    assert app.slider(key="single_probe_opacity").value == 50
    assert app.toggle(key="single_probe_outside").value is False
    table = app.dataframe[0].value
    assert len(table) == 9 and sorted(table["kind"].unique()) == ["bottom", "regular"]
    app.slider(key="single_probe_opacity").set_value(90).run()
    app.toggle(key="single_probe_outside").set_value(True).run()
    assert not app.exception and stubs.PREDICT_CALLS["n"] == 1


def test_small_image_explains_missing_tile_map(app):
    _run_probe(app, _png(w=300, h=200))
    assert not app.exception
    assert any("repeats it to fill its tiles" in i.value for i in app.info)
    assert [m.label for m in app.metric] == PROBE_METRICS
    values = {m.label: m.value for m in app.metric}
    assert values["Outside upstream score"] == "0%" and values["Coverage"] == "100.00%"
    assert not [s for s in app.slider if s.key == "single_probe_opacity"]


def test_batch_probe_view_matches_single_view(app):
    png = _png(w=1008, h=700)
    app.file_uploader(key="batch_upload").set_value([("car.png", png, "image/png")])
    app.run()
    app.radio(key="batch_choice").set_value("PROBE-DINOv2").run()
    app.button(key="batch_run").click()
    app.run()
    assert not app.exception
    batch_values = [m.value for m in app.metric]
    assert [m.label for m in app.metric] == PROBE_METRICS
    app.slider(key="batch_probe_opacity").set_value(20).run()
    assert not app.exception and stubs.PREDICT_CALLS["n"] == 1
    _run_probe(app, png)
    values = [m.value for m in app.metric]
    n = len(PROBE_METRICS)
    assert values[:n] == values[n:] == batch_values


# --- legend and hover chart (probe-tile-legend) ------------------------------

import json  # noqa: E402


def _probe_chart_specs(at):
    return [json.loads(c.proto.spec) for c in at.get("vega_lite_chart")]


def _tooltip_fields(spec):
    return [f["field"] for f in spec["layer"][1]["encoding"]["tooltip"]]


def test_single_view_renders_chart_with_legend_and_tile_tooltips(app, no_network):
    _run_probe(app, _png(w=1008, h=700))
    assert not app.exception and no_network == []
    (spec,) = _probe_chart_specs(app)
    legend = spec["layer"][1]["encoding"]["color"]["legend"]
    assert legend["orient"] == "bottom" and legend["direction"] == "horizontal"
    assert spec["autosize"]["type"] == "pad"  # Streamlit keeps our sizing: legend below, not over, the photo
    assert legend["values"] == [0, 0.25, 0.5, 0.75, 1]
    assert _tooltip_fields(spec) == ["Probability", "Tiles", "Box (px)"]
    assert "Hover over the map" in " ".join(c.value for c in app.caption)
    app.slider(key="single_probe_opacity").set_value(80).run()
    app.toggle(key="single_probe_outside").set_value(True).run()
    assert not app.exception and stubs.PREDICT_CALLS["n"] == 1
    assert len(_probe_chart_specs(app)) == 1


def test_batch_chart_has_same_tooltip_values_as_single(app):
    png = _png(w=1008, h=700)
    app.file_uploader(key="batch_upload").set_value([("car.png", png, "image/png")])
    app.run()
    app.radio(key="batch_choice").set_value("PROBE-DINOv2").run()
    app.button(key="batch_run").click()
    app.run()
    assert not app.exception
    (batch_spec,) = _probe_chart_specs(app)
    assert _tooltip_fields(batch_spec) == ["Probability", "Tiles", "Box (px)"]
    _run_probe(app, png)
    single_spec, batch_again = _probe_chart_specs(app)
    assert stubs.PREDICT_CALLS["n"] == 2
    assert single_spec["layer"][1]["encoding"] == batch_again["layer"][1]["encoding"]


def test_padded_image_renders_no_chart(app):
    _run_probe(app, _png(w=300, h=200))
    assert not app.exception and _probe_chart_specs(app) == []
