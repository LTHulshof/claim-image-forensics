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


# --- folder, labelled dataset and benchmarks -----------------------------------------

def test_run_folder_equals_the_batch_rows_and_writes_the_csv(stub_models, tmp_path):
    from forensics import batch

    folder = tmp_path / "photos"
    folder.mkdir()
    for i, (w, h) in enumerate([(1008, 700), (600, 520)]):
        stubs.image(w, h, seed=i).save(folder / f"p{i}.png")
    (folder / "notes.txt").write_text("not an image")
    session = _session()
    table, items = notebook.run_folder(session, folder, tmp_path / "out")
    assert list(table["filename"]) == ["p0.png", "p1.png"] and list(table.columns) == batch.CSV_COLUMNS
    expected = pd.DataFrame([batch.row(i) for i in items], columns=batch.CSV_COLUMNS)
    pd.testing.assert_frame_equal(table, expected)
    assert (tmp_path / "out" / "folder.csv").read_bytes() == batch.to_csv([batch.row(i) for i in items])


def test_run_dataset_equals_the_evaluation_cli(stub_models, dataset_tree, permissions, tmp_path):
    from evaluation import dataset, metrics, run

    session = _session()
    per_image, tables = notebook.run_dataset(session, dataset_tree, tmp_path / "out")
    expected = run.evaluate(dataset.scan(dataset_tree), session.detectors, "public", session.settings.image_batch_size)
    cost = [c for c in expected.columns if c.endswith(("_time_s", "_peak_mem_mb"))]   # differ per run
    pd.testing.assert_frame_equal(per_image.drop(columns=cost), expected.drop(columns=cost))
    assert set(tables) == set(metrics.summarise(expected))
    assert (tmp_path / "out" / "dataset.csv").exists() and (tmp_path / "out" / "dataset_summary.csv").exists()


def test_benchmark_dry_run_writes_nothing_and_the_run_writes_results(stub_models, tmp_path):
    from test_benchmark_eval import _big_benchmark

    root = _big_benchmark(tmp_path / "bench", sizes={"core": (2, 2), "cf": (1, 2)})
    session = _session()
    eta = notebook.benchmark_dry_run(session, root, ["core"], ["probe"])
    assert set(eta) == {"probe"} and not (tmp_path / "out").exists()
    table = notebook.run_benchmark(session, tmp_path / "out", root, ["core", "cf"], ["probe"], limit=None)
    assert set(table["model"]) == {"probe"} and set(table["benchmark"]) == {"core", "cf", "all"}
    assert {"predictions.csv", "tiles.csv", "results.json", "metrics.csv"} <= {p.name for p in (tmp_path / "out").iterdir()}
    again = notebook.run_benchmark(session, tmp_path / "out", root, ["core", "cf"], ["probe"])   # resumes
    pd.testing.assert_frame_equal(again.drop(columns=["time_mean_s", "time_p95_s", "peak_mem_mb"]),
                                  table.drop(columns=["time_mean_s", "time_p95_s", "peak_mem_mb"]))


# --- the notebook itself -------------------------------------------------------------

import json  # noqa: E402

NOTEBOOK = REPO / "notebooks" / "runtool.ipynb"
PARAMETERS = ["SOURCE", "MODELS", "DEVICE", "DTYPE", "IMAGE_BATCH_SIZE", "PROBE_PATCH_BATCH_SIZE",
              "DINOLIZER_WINDOW_BATCH_SIZE", "IMAGE_PATH", "PROBE_OPACITY", "PROBE_SHOW_OUTSIDE", "DINOLIZER_KIND",
              "DINOLIZER_OPACITY", "REGION_ORDER", "FOLDER_PATH", "DETAIL_INDEX", "DATASET_PATH", "BENCHMARK_ROOT",
              "BENCHMARKS", "BENCHMARK_MODELS", "LIMIT", "SEED", "THRESHOLD", "BENCHMARK_OUT", "OUT_DIR"]


def _code_cells():
    nb = json.loads(NOTEBOOK.read_text())
    return [c for c in nb["cells"] if c["cell_type"] == "code"], nb


def test_notebook_is_committed_without_outputs():
    cells, nb = _code_cells()
    assert all(c["outputs"] == [] and c["execution_count"] is None for c in cells)
    assert nb["nbformat"] == 4


def test_parameters_cell_defines_every_parameter_and_the_other_cells_stay_short():
    cells, _ = _code_cells()
    namespace = {}
    exec("".join(cells[1]["source"]), namespace)                    # cell 0 finds the repository root
    assert [p for p in PARAMETERS if p not in namespace] == []
    assert namespace["SOURCE"] == "public" and namespace["DEVICE"] == "auto"
    for cell in cells[:1] + cells[2:]:
        lines = [l for l in "".join(cell["source"]).splitlines() if l.strip()]
        assert len(lines) <= 5, lines
        assert "def " not in "".join(cell["source"]) and "class " not in "".join(cell["source"])


def test_every_section_runs_in_order_with_stub_models(stub_models, dataset_tree, tmp_path, monkeypatch):
    from test_benchmark_eval import _big_benchmark

    monkeypatch.chdir(REPO / "notebooks")                            # as VS Code starts it; restored afterwards
    folder = tmp_path / "photos"
    folder.mkdir()
    for i, (w, h) in enumerate([(1008, 700), (600, 520)]):
        stubs.image(w, h, seed=i).save(folder / f"p{i}.png")
    bench = _big_benchmark(tmp_path / "bench", sizes={"core": (2, 2), "reddit": (1, 1), "cf": (1, 2)})
    overrides = {"FOLDER_PATH": str(folder), "DATASET_PATH": str(dataset_tree), "BENCHMARK_ROOT": str(bench),
                 "OUT_DIR": str(tmp_path / "out"), "BENCHMARK_OUT": str(tmp_path / "out" / "bench"),
                 "LIMIT": None, "DEVICE": "cpu"}
    cells, _ = _code_cells()
    shown = []
    namespace = {"display": lambda *objs: shown.extend(objs)}
    for i, cell in enumerate(cells):
        exec("".join(cell["source"]), namespace)
        if i == 1:
            namespace.update(overrides)
    assert {"folder.csv", "dataset.csv", "dataset_summary.csv"} <= {p.name for p in (tmp_path / "out").iterdir()}
    assert (tmp_path / "out" / "bench" / "metrics.csv").exists()
    assert len(namespace["folder_table"]) == 2 and namespace["image"].size == (1008, 700)   # DETAIL_INDEX 0
    assert namespace["probe_metrics"]["Tiles > 0.5"].endswith("/ 9") and len(namespace["dataset_table"]) == 8
    assert namespace["session"].detectors == {}                     # the last cell freed the models

    # A changed parameter is used on re-run, without a new kernel: only PROBE for the folder.
    namespace["MODELS"] = ["probe"]
    exec("".join(cells[2]["source"]), namespace)                    # setup again
    exec("".join(cells[6]["source"]), namespace)                    # folder
    table = namespace["folder_table"]
    assert table["probe_score"].ne("").all() and table["dinolizer_max"].eq("").all()
