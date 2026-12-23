import pandas as pd
import pytest

import stubs
from evaluation import dataset, run
from forensics.gates import GateClosed


def _detectors():
    return {"probe": stubs.probe_stub(), "dinolizer": stubs.dinolizer_stub()}


def test_public_test_images_need_no_gate(dataset_tree, permissions):
    df = run.evaluate(dataset.scan(dataset_tree), _detectors(), "public")
    assert len(df) == 8


def test_customer_source_needs_licence_gate(dataset_tree, permissions):
    permissions(licence=False, customer=True)
    with pytest.raises(GateClosed, match="Model usage"):
        run.evaluate(dataset.scan(dataset_tree), _detectors(), "customer")


def test_customer_source_needs_customer_gate(dataset_tree, permissions):
    permissions(licence=True, customer=False)
    with pytest.raises(GateClosed, match="customer data"):
        run.evaluate(dataset.scan(dataset_tree), _detectors(), "customer")


def test_evaluate_public_dataset_with_stubs(dataset_tree, permissions):
    df = run.evaluate(dataset.scan(dataset_tree), _detectors(), "public", image_batch_size=3)
    assert len(df) == 8
    assert {"category", "manipulation_type", "path", "loc_f1", "loc_iou", "gt_area_pct"} <= set(df.columns)
    e1 = df[df["filename"] == "e1.png"].iloc[0]
    assert e1["loc_iou"] > 0.9 and e1["gt_area_pct"] == pytest.approx(50.0)
    assert set(run.batch.CSV_COLUMNS) <= set(df.columns)
    assert e1["dinolizer_regions"] == 1 and e1["dinolizer_largest_region_pct"] == pytest.approx(50, abs=5)
    assert e1["dinolizer_area_pct_090"] > 40 and e1["dinolizer_top01pct_mean"] > 0.9
    assert e1["probe_tiles"] >= 1 and 0 <= e1["probe_max_tile_score"] <= 1 and "probe_unanalysed_pct" in df.columns
    assert pd.isna(df[df["filename"] == "e3.png"].iloc[0]["loc_iou"])
    tables = run.metrics.summarise(df)
    assert set(tables["by_area"]["area_bin"]) == {"<1%", ">20%", "no mask"}
    summary = run.summary_csv(tables).decode()
    assert summary.startswith("table,") and "by_manipulation_type" in summary


def test_cli_refuses_customer_source_without_gate(dataset_tree, permissions, tmp_path, capsys):
    permissions(licence=True)
    code = run.main(["--dataset", str(dataset_tree), "--source", "customer", "--out", str(tmp_path / "r.csv")])
    assert code == 2 and "Refused" in capsys.readouterr().out
    assert not (tmp_path / "r.csv").exists()


def test_cli_reports_unavailable_models(dataset_tree, permissions, tmp_path, capsys, monkeypatch):
    from forensics.registry import Loaded

    class Unavailable:
        available = False
        unavailable_reason = "weights not downloaded (stub)"

    monkeypatch.setattr(run, "build", lambda key, settings: Loaded(Unavailable()))
    code = run.main(["--dataset", str(dataset_tree), "--source", "public", "--out", str(tmp_path / "r.csv"),
                     "--device", "cpu"])
    assert code == 1 and "unavailable" in capsys.readouterr().out
