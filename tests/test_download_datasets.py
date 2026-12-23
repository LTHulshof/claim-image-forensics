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
    done = dd.run(tmp_path, dd.files(), hub, log=lambda *_: None)
    assert [c[1] for c in hub.calls] == ["core/test-00000-of-00013.parquet", "reddit/test-00000-of-00005.parquet",
                                          "data/CompEval-00001-of-00413.parquet",
                                          "data/CompEval-00000-of-00413.parquet"]
    assert [c[2] for c in hub.calls] == [dd.OPENFAKE_REVISION] * 2 + [dd.COMMFOR_REVISION] * 2
    assert {c[3] for c in hub.calls} == {"dataset"}
    assert done["cf"][0] == tmp_path / "datasets" / "cf" / "CompEval-00001-of-00413.parquet"
    assert all(p.exists() for paths in done.values() for p in paths)


def test_present_file_with_right_size_is_not_downloaded_again(tmp_path, monkeypatch):
    hub = FakeHub(_small(monkeypatch))
    dd.run(tmp_path, dd.files(), hub, log=lambda *_: None)
    again = FakeHub()
    dd.run(tmp_path, dd.files(), again, log=lambda *_: None)
    assert again.calls == []


def test_present_file_with_wrong_size_stops_the_run(tmp_path, monkeypatch):
    hub = FakeHub(_small(monkeypatch))
    target = dd.files("core")[0].local(tmp_path)
    target.parent.mkdir(parents=True)
    target.write_bytes(b"xx")
    with pytest.raises(dd.DownloadError, match="2 bytes, expected 3"):
        dd.run(tmp_path, dd.files(), hub, log=lambda *_: None)
    assert hub.calls == []


def test_downloaded_file_with_wrong_size_stops_the_run(tmp_path, monkeypatch):
    sizes = _small(monkeypatch)
    hub = FakeHub({**sizes, "reddit/test-00000-of-00005.parquet": 9})
    with pytest.raises(dd.DownloadError, match="9 bytes, expected 4"):
        dd.run(tmp_path, dd.files(), hub, log=lambda *_: None)
    assert [c[1] for c in hub.calls][-1] == "reddit/test-00000-of-00005.parquet"   # CF never started


def test_failed_download_names_the_file_and_stops_before_the_next_benchmark(tmp_path, monkeypatch):
    hub = FakeHub(_small(monkeypatch), fail="core/test-00000-of-00013.parquet")
    with pytest.raises(dd.DownloadError, match="ComplexDataLab/OpenFake/core/test-00000-of-00013.parquet"):
        dd.run(tmp_path, dd.files(), hub, log=lambda *_: None)
    assert len(hub.calls) == 1


def test_main_reports_a_download_error_and_exits_1(tmp_path, monkeypatch, capsys):
    _small(monkeypatch)
    monkeypatch.setattr(dd, "hf_download", FakeHub(fail="core/test-00000-of-00013.parquet"))
    assert dd.main(["--root", str(tmp_path), "--only", "core"]) == 1
    assert "error:" in capsys.readouterr().err
