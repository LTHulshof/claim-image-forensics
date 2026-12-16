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
    assert "P(AI-generated)" in labels and "Area > 0.5" in labels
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
