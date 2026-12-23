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
