"""run.sh must start offline and never install or download anything."""
import os
import shutil
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

STUB_PYTHON = """#!/usr/bin/env bash
echo "$@" >> "$(dirname "$0")/calls.log"
env | grep -E '^(HF_HUB_OFFLINE|TRANSFORMERS_OFFLINE|HF_HUB_DISABLE_TELEMETRY|PYTORCH_ENABLE_MPS_FALLBACK|NO_ALBUMENTATIONS_UPDATE)=' >> "$(dirname "$0")/env.log"
exit 0
"""


def _copy_run_sh(tmp_path: Path) -> Path:
    target = tmp_path / "run.sh"
    shutil.copy(REPO / "run.sh", target)
    target.chmod(0o755)
    return target


def test_run_sh_without_venv_prints_install_hint(tmp_path):
    run_sh = _copy_run_sh(tmp_path)
    result = subprocess.run([str(run_sh)], capture_output=True, text=True)
    assert result.returncode == 1
    assert "./install.sh" in result.stderr


def test_run_sh_starts_streamlit_offline_without_pip(tmp_path):
    run_sh = _copy_run_sh(tmp_path)
    bin_dir = tmp_path / ".venv" / "bin"
    bin_dir.mkdir(parents=True)
    stub = bin_dir / "python"
    stub.write_text(STUB_PYTHON)
    stub.chmod(0o755)

    result = subprocess.run([str(run_sh)], capture_output=True, text=True, env={"PATH": os.environ["PATH"]})
    assert result.returncode == 0, result.stderr

    calls = (bin_dir / "calls.log").read_text()
    assert "pip" not in calls
    assert "-m streamlit run app.py --server.address 127.0.0.1" in calls
    env = (bin_dir / "env.log").read_text()
    for var in ("HF_HUB_OFFLINE=1", "TRANSFORMERS_OFFLINE=1", "HF_HUB_DISABLE_TELEMETRY=1", "PYTORCH_ENABLE_MPS_FALLBACK=1",
                "NO_ALBUMENTATIONS_UPDATE=1"):
        assert var in env


def test_requirements_are_exactly_pinned():
    lines = [l.strip() for l in (REPO / "requirements.txt").read_text().splitlines()]
    reqs = [l for l in lines if l and not l.startswith("#")]
    assert reqs, "requirements.txt is empty"
    assert all("==" in r for r in reqs), [r for r in reqs if "==" not in r]


def test_altair_is_pinned_for_the_tile_chart():
    lines = (REPO / "requirements.txt").read_text().splitlines()
    assert "altair==6.4.0" in lines


def test_streamlit_config_is_local_and_without_usage_stats():
    config = (REPO / ".streamlit" / "config.toml").read_text()
    assert 'address = "127.0.0.1"' in config
    assert "gatherUsageStats = false" in config


def test_pyarrow_is_pinned_for_the_benchmark_parquet_files():
    import pyarrow

    reqs = (REPO / "requirements.txt").read_text().splitlines()
    assert f"pyarrow=={pyarrow.__version__}" in reqs
