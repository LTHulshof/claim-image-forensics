import io
import subprocess

import pytest

import download_datasets as dd
from conftest import REPO


def test_benchmarks_run_in_order_core_reddit_cf():
    assert dd.ORDER == ("core", "reddit", "cf")
    keys = [f.benchmark.key for f in dd.files()]
    assert keys == sorted(keys, key=dd.ORDER.index)
    assert keys[:2] == ["core", "reddit"]
    assert dd.files()[0].path == "core/test-00000-of-00013.parquet"
    assert dd.files()[1].path == "reddit/test-00000-of-00005.parquet"


def test_every_file_is_pinned_to_a_full_revision():
    for f in dd.files():
        assert len(f.benchmark.revision) == 40 and f.size > 0


@pytest.mark.parametrize("only", ["core", "reddit", "cf"])
def test_only_limits_to_one_benchmark(only):
    assert {f.benchmark.key for f in dd.files(only)} <= {only}


def test_dry_run_lists_files_and_downloads_nothing(monkeypatch):
    monkeypatch.setattr(dd, "download", lambda *a, **k: pytest.fail("dry run downloaded"), raising=False)
    out = io.StringIO()
    dd.dry_run(dd.files("core"), out=out)
    text = out.getvalue()
    assert "core/test-00000-of-00013.parquet" in text and "5.14 GB" in text and "nothing downloaded" in text


def test_local_layout_is_datasets_per_benchmark(tmp_path):
    f = dd.files("reddit")[0]
    assert f.local(tmp_path) == tmp_path / "datasets" / "reddit" / "test-00000-of-00005.parquet"


@pytest.mark.parametrize("path", ["datasets/core/x.parquet", "images/cf/a.png", "labels.csv"])
def test_output_folders_are_gitignored(path):
    result = subprocess.run(["git", "check-ignore", "-q", path], cwd=REPO)
    assert result.returncode == 0, f"{path} is not gitignored"


# --- download, size check, resume -------------------------------------------

class FakeHub:
    """Stands in for hf_hub_download: writes `size` bytes where the real one would (repo sub-folder kept)."""

    def __init__(self, sizes=None, fail=None):
        self.calls, self.sizes, self.fail = [], sizes or {}, fail

    def __call__(self, *, repo_id, filename, revision, repo_type, local_dir):
        self.calls.append((repo_id, filename, revision, repo_type))
        if filename == self.fail:
            raise OSError("connection reset")
        path = local_dir / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x" * self.sizes[filename])
        return str(path)


def _small(monkeypatch, cf=(("data/CompEval-00001-of-00413.parquet", 7), ("data/CompEval-00000-of-00413.parquet", 5))):
    monkeypatch.setattr(dd, "OPENFAKE_FILES", {"core": (("core/test-00000-of-00013.parquet", 3),),
                                                "reddit": (("reddit/test-00000-of-00005.parquet", 4),)})
    monkeypatch.setattr(dd, "CF_FILES", cf)
    return {path: size for path, size in [*dd.OPENFAKE_FILES["core"], *dd.OPENFAKE_FILES["reddit"], *cf]}


def test_downloads_in_order_with_pinned_revision_and_flat_layout(tmp_path, monkeypatch):
    hub = FakeHub(_small(monkeypatch))
    done = dd.run(tmp_path, dd.files(), hub, extract_images=False, log=lambda *_: None)
    assert [c[1] for c in hub.calls] == ["core/test-00000-of-00013.parquet", "reddit/test-00000-of-00005.parquet",
                                          "data/CompEval-00001-of-00413.parquet",
                                          "data/CompEval-00000-of-00413.parquet"]
    assert [c[2] for c in hub.calls] == [dd.OPENFAKE_REVISION] * 2 + [dd.COMMFOR_REVISION] * 2
    assert {c[3] for c in hub.calls} == {"dataset"}
    assert done["cf"][0] == tmp_path / "datasets" / "cf" / "CompEval-00001-of-00413.parquet"
    assert all(p.exists() for paths in done.values() for p in paths)


def test_present_file_with_right_size_is_not_downloaded_again(tmp_path, monkeypatch):
    hub = FakeHub(_small(monkeypatch))
    dd.run(tmp_path, dd.files(), hub, extract_images=False, log=lambda *_: None)
    again = FakeHub()
    dd.run(tmp_path, dd.files(), again, extract_images=False, log=lambda *_: None)
    assert again.calls == []


def test_present_file_with_wrong_size_stops_the_run(tmp_path, monkeypatch):
    hub = FakeHub(_small(monkeypatch))
    target = dd.files("core")[0].local(tmp_path)
    target.parent.mkdir(parents=True)
    target.write_bytes(b"xx")
    with pytest.raises(dd.DownloadError, match="2 bytes, expected 3"):
        dd.run(tmp_path, dd.files(), hub, extract_images=False, log=lambda *_: None)
    assert hub.calls == []


def test_downloaded_file_with_wrong_size_stops_the_run(tmp_path, monkeypatch):
    sizes = _small(monkeypatch)
    hub = FakeHub({**sizes, "reddit/test-00000-of-00005.parquet": 9})
    with pytest.raises(dd.DownloadError, match="9 bytes, expected 4"):
        dd.run(tmp_path, dd.files(), hub, extract_images=False, log=lambda *_: None)
    assert [c[1] for c in hub.calls][-1] == "reddit/test-00000-of-00005.parquet"   # CF never started


def test_failed_download_names_the_file_and_stops_before_the_next_benchmark(tmp_path, monkeypatch):
    hub = FakeHub(_small(monkeypatch), fail="core/test-00000-of-00013.parquet")
    with pytest.raises(dd.DownloadError, match="ComplexDataLab/OpenFake/core/test-00000-of-00013.parquet"):
        dd.run(tmp_path, dd.files(), hub, extract_images=False, log=lambda *_: None)
    assert len(hub.calls) == 1


def test_main_reports_a_download_error_and_exits_1(tmp_path, monkeypatch, capsys):
    _small(monkeypatch)
    monkeypatch.setattr(dd, "hf_download", FakeHub(fail="core/test-00000-of-00013.parquet"))
    assert dd.main(["--root", str(tmp_path), "--only", "core", "--download-only"]) == 1
    assert "error:" in capsys.readouterr().err


# --- extraction and labels.csv -----------------------------------------------

import csv  # noqa: E402

import numpy as np  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
from PIL import Image  # noqa: E402


def _img(fmt, seed):
    buf = io.BytesIO()
    arr = np.random.default_rng(seed).integers(0, 256, (8, 8, 3), dtype=np.uint8)
    Image.fromarray(arr).save(buf, format=fmt)
    return buf.getvalue()


def _openfake(path, labels):
    images = [{"bytes": _img("JPEG" if i % 2 else "PNG", i), "path": None} for i in range(len(labels))]
    table = pa.table({"image": images, "prompt": ["p"] * len(labels), "label": labels,
                      "model": [f"gen{i}" for i in range(len(labels))]})
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path, row_group_size=2)
    return [im["bytes"] for im in images]


def _commfor(path, labels):
    images = [_img("JPEG", 100 + i) for i in range(len(labels))]
    table = pa.table({"image_name": [f"{i}.jpg" for i in range(len(labels))], "format": ["JPEG"] * len(labels),
                      "image_data": pa.array(images, pa.binary()), "model_name": ["DFGAN"] * len(labels),
                      "label": pa.array(labels, pa.int64())})
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)
    return images


@pytest.fixture
def tiny(tmp_path, monkeypatch):
    """Small parquet files of both schemas, served by a fake hub that copies them."""
    src = tmp_path / "src"
    core = _openfake(src / "core/test-00000-of-00013.parquet", ["real", "fake", "fake"])
    reddit = _openfake(src / "reddit/test-00000-of-00005.parquet", ["fake", "real"])
    cf = _commfor(src / "data/CompEval-00007-of-00413.parquet", [0, 1, 1, 0])
    sizes = {p: (src / p).stat().st_size for p in ("core/test-00000-of-00013.parquet",
                                                   "reddit/test-00000-of-00005.parquet",
                                                   "data/CompEval-00007-of-00413.parquet")}
    monkeypatch.setattr(dd, "OPENFAKE_FILES", {"core": (("core/test-00000-of-00013.parquet",
                                                         sizes["core/test-00000-of-00013.parquet"]),),
                                               "reddit": (("reddit/test-00000-of-00005.parquet",
                                                           sizes["reddit/test-00000-of-00005.parquet"]),)})
    monkeypatch.setattr(dd, "CF_FILES", (("data/CompEval-00007-of-00413.parquet",
                                          sizes["data/CompEval-00007-of-00413.parquet"]),))

    def hub(*, repo_id, filename, revision, repo_type, local_dir):
        target = local_dir / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((src / filename).read_bytes())
        return str(target)

    root = tmp_path / "root"
    return root, hub, {"core": core, "reddit": reddit, "cf": cf}


def _labels(root):
    with (root / "labels.csv").open() as fh:
        return list(csv.DictReader(fh))


def test_images_are_byte_identical_and_labels_csv_has_one_row_per_image(tiny):
    root, hub, originals = tiny
    lines = []
    dd.run(root, dd.files(), hub, log=lines.append)
    rows = _labels(root)
    assert list(rows[0]) == dd.LABEL_COLUMNS
    assert [r["benchmark"] for r in rows] == ["core"] * 3 + ["reddit"] * 2 + ["cf"] * 4
    for r in rows:
        data = (root / r["file"]).read_bytes()
        assert data == originals[r["benchmark"]][int(r["row"])]
    assert [r["label"] for r in rows] == ["real", "ai", "ai", "ai", "real", "real", "ai", "ai", "real"]
    assert [r["label_raw"] for r in rows][-4:] == ["0", "1", "1", "0"]
    assert rows[0]["file"] == "images/core/test-00000-of-00013-000000.png"
    assert rows[1]["file"].endswith("-000001.jpg") and rows[0]["generator"] == "gen0"
    assert rows[-1]["source_parquet"] == "datasets/cf/CompEval-00007-of-00413.parquet"
    text = "\n".join(map(str, lines))
    assert "Total" in text and "CC BY-NC-SA 4.0" in text and "internal research and evaluation" in text


def test_second_run_rewrites_no_images_and_rebuilds_the_same_labels(tiny):
    root, hub, _ = tiny
    dd.run(root, dd.files(), hub, log=lambda *_: None)
    first = _labels(root)
    stamps = {p: p.stat().st_mtime_ns for p in (root / "images").rglob("*.*")}
    lines = []
    dd.run(root, dd.files(), hub, log=lines.append)
    assert {p: p.stat().st_mtime_ns for p in (root / "images").rglob("*.*")} == stamps
    assert any("0 new" in str(line) for line in lines)
    assert _labels(root) == first


def test_only_one_benchmark_still_lists_every_present_parquet_in_labels(tiny):
    root, hub, _ = tiny
    dd.run(root, dd.files(), hub, log=lambda *_: None)
    dd.run(root, dd.files("cf"), hub, log=lambda *_: None)
    assert len(_labels(root)) == 9


def test_unknown_label_stops_the_run_and_names_file_and_row(tmp_path):
    path = tmp_path / "datasets" / "core" / "test-00000-of-00013.parquet"
    _openfake(path, ["real", "maybe"])
    with pytest.raises(dd.ExtractError, match=r"test-00000-of-00013.parquet row 1: unknown label 'maybe'"):
        dd.label_rows(path, dd.BENCHMARKS["core"], tmp_path)


def test_summary_counts_real_and_ai_per_benchmark(tiny):
    root, hub, _ = tiny
    dd.run(root, dd.files(), hub, extract_images=False, log=lambda *_: None)
    text = dd.summary(root, dd.write_labels(root, log=lambda *_: None))
    core = next(line for line in text.splitlines() if line.startswith("OpenFake Core"))
    assert core.split()[2:6] == ["1", "3", "1", "2"]
    total = next(line for line in text.splitlines() if line.startswith("Total"))
    assert total.split()[1:5] == ["3", "9", "4", "5"]
