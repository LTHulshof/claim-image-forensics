import json
import os
import socket
import subprocess
import sys

import pytest
import torch

from forensics import runtime, upstream


def test_go_offline_sets_all_variables(monkeypatch):
    for key in runtime.OFFLINE_ENV:
        monkeypatch.delenv(key, raising=False)
    runtime.go_offline()
    for key, value in runtime.OFFLINE_ENV.items():
        assert os.environ[key] == value


def test_offline_is_set_before_transformers_import():
    code = ("import sys; from forensics import runtime; runtime.go_offline(); "
            "assert 'transformers' not in sys.modules; import transformers, os; "
            "print(os.environ['HF_HUB_OFFLINE'])")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         cwd=upstream.THIRD_PARTY_DIR.parent)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "1"


@pytest.mark.parametrize("mps,cuda,preferred,expected", [
    (True, False, None, "mps"), (False, False, None, "cpu"), (True, False, "cpu", "cpu"),
    (False, False, "mps", "cpu"), (True, False, "auto", "mps"),
    (False, True, None, "cuda"), (False, True, "cuda", "cuda"), (False, False, "cuda", "cpu"),
    (False, True, "cpu", "cpu"), (False, True, "mps", "cpu"), (True, True, "cuda", "cuda"),
])
def test_select_device(monkeypatch, mps, cuda, preferred, expected):
    monkeypatch.delenv("FORENSICS_DEVICE", raising=False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)
    monkeypatch.setattr(runtime, "cuda_usable", lambda: cuda)
    assert runtime.select_device(preferred) == expected


def test_available_devices_fastest_first(monkeypatch):
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    monkeypatch.setattr(runtime, "cuda_usable", lambda: True)
    assert runtime.available_devices() == ["cuda", "cpu"]
    monkeypatch.setattr(runtime, "cuda_usable", lambda: False)
    assert runtime.available_devices() == ["cpu"]


def test_select_device_env_override(monkeypatch):
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    monkeypatch.setenv("FORENSICS_DEVICE", "cpu")
    assert runtime.select_device() == "cpu"
    monkeypatch.setattr(runtime, "cuda_usable", lambda: True)
    monkeypatch.setenv("FORENSICS_DEVICE", "cuda")
    assert runtime.select_device() == "cuda"


def test_select_device_rejects_unknown():
    with pytest.raises(ValueError, match="mps, cuda or cpu"):
        runtime.select_device("tpu")


@pytest.mark.parametrize("capability,archs,expected", [
    ((6, 1), ["sm_50", "sm_60", "sm_70", "sm_75", "sm_80", "sm_86", "sm_90"], True),   # GTX 1050, cu126
    ((6, 1), ["sm_75", "sm_80", "sm_86", "sm_90", "sm_100", "sm_120"], False),         # GTX 1050, CUDA 13
    ((8, 9), ["sm_75", "sm_80", "sm_86", "sm_90", "sm_100", "sm_120"], True),          # RTX 4090: sm_86 runs on 8.9
    ((12, 0), ["sm_80", "sm_90", "sm_100", "sm_120"], True),
    ((7, 0), ["sm_75", "sm_80", "compute_70"], True),                                  # PTX
    ((6, 1), ["sm_90a", "compute_75"], False),
])
def test_cuda_usable_checks_the_gpu_against_the_build(monkeypatch, capability, archs, expected):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: capability)
    monkeypatch.setattr(torch.cuda, "get_arch_list", lambda: archs)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device=None: f"GPU {capability}")
    assert runtime.cuda_usable() is expected


def test_cuda_usable_false_without_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert runtime.cuda_usable() is False


def test_unsupported_gpu_is_reported_once(monkeypatch, caplog):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (3, 5))
    monkeypatch.setattr(torch.cuda, "get_arch_list", lambda: ["sm_75"])
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device=None: "Old test GPU")
    monkeypatch.setattr(runtime, "_warned_unsupported_gpus", set())
    runtime.cuda_usable()
    runtime.cuda_usable()
    assert caplog.text.count("not supported by this torch build") == 1


def _write_validation(models_dir, **report):
    (models_dir / runtime.FP16_VALIDATION_FILE).write_text(json.dumps({"probe": report}))


def test_fp32_is_default_and_fp16_needs_validation(tmp_path):
    sums = {"probe.pth": "abc"}
    assert runtime.resolve_dtype("fp32", "probe", sums, tmp_path).name == "fp32"
    refused = runtime.resolve_dtype("fp16", "probe", sums, tmp_path)
    assert refused.name == "fp32" and "no FP16 validation" in refused.reason


@pytest.mark.parametrize("report,expected_reason", [
    ({"passed": False, "checksums": {"probe.pth": "abc"}, "n_images": 8}, "failed"),
    ({"passed": True, "checksums": {"probe.pth": "other"}, "n_images": 8}, "different checkpoints"),
    ({"passed": True, "checksums": {"probe.pth": "abc"}, "n_images": 7}, "fewer than 8"),
])
def test_fp16_refused_for_invalid_validation(tmp_path, report, expected_reason):
    _write_validation(tmp_path, **report)
    decision = runtime.resolve_dtype("fp16", "probe", {"probe.pth": "abc"}, tmp_path)
    assert decision.name == "fp32" and expected_reason in decision.reason


def test_fp16_allowed_after_passed_validation(tmp_path):
    _write_validation(tmp_path, passed=True, checksums={"probe.pth": "abc"}, n_images=8, date="2027-01-01")
    decision = runtime.resolve_dtype("fp16", "probe", {"probe.pth": "abc"}, tmp_path)
    assert decision.name == "fp16" and decision.torch_dtype == torch.float16


def test_fp16_validated_on_another_device_is_refused(tmp_path):
    _write_validation(tmp_path, passed=True, checksums={"probe.pth": "abc"}, n_images=8, device="mps")
    sums = {"probe.pth": "abc"}
    assert runtime.resolve_dtype("fp16", "probe", sums, tmp_path, device="mps").name == "fp16"
    refused = runtime.resolve_dtype("fp16", "probe", sums, tmp_path, device="cuda")
    assert refused.name == "fp32" and "validated on mps, not on cuda" in refused.reason


def test_memory_probe_cpu_reports_growth():
    with runtime.MemoryProbe("cpu") as probe:
        block = bytearray(300 * 1024 * 1024)
        block[::4096] = b"x" * len(block[::4096])
    assert probe.source == "process_rss_delta"
    assert probe.peak_mb >= 0


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS not available")
def test_memory_probe_mps_sees_allocation():
    with runtime.MemoryProbe("mps", interval=0.01) as probe:
        x = torch.ones(64 * 1024 * 1024, device="mps")  # 256 MB
        runtime.sync("mps")
        import time
        time.sleep(0.05)
        del x
    assert probe.source == "mps_driver"
    assert probe.peak_mb >= 200


@pytest.mark.skipif(not runtime.cuda_usable(), reason="no supported CUDA GPU")
def test_memory_probe_cuda_sees_allocation():
    with runtime.MemoryProbe("cuda") as probe:
        x = torch.ones(64 * 1024 * 1024, device="cuda")  # 256 MB
        runtime.sync("cuda")
        del x
    assert probe.source == "cuda_reserved"
    assert probe.peak_mb >= 250


def test_no_network_fixture_blocks_outbound(no_network):
    with pytest.raises(ConnectionRefusedError):
        socket.create_connection(("93.184.216.34", 443), timeout=1)
    assert no_network


def test_ensure_on_path_rejects_wrong_commit(tmp_path):
    fake = upstream.Upstream("fake", "https://example.org/fake.git", "0" * 40)
    with pytest.raises(upstream.UpstreamMissing, match="not found"):
        upstream.ensure_on_path(fake, tmp_path)
    repo = tmp_path / "fake"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    with pytest.raises(upstream.UpstreamMissing, match="expected"):
        upstream.ensure_on_path(fake, tmp_path)


@pytest.mark.skipif(not upstream.checkout_dir(upstream.PROBE).exists(), reason="upstream not cloned")
def test_ensure_on_path_accepts_pinned_checkout():
    root = upstream.ensure_on_path(upstream.PROBE)
    assert (root / "model" / "dino_classifier.py").exists()


def test_repeated_go_offline_does_not_warn(monkeypatch, caplog):
    import transformers  # noqa: F401  (already imported is fine once offline was set first)

    runtime.go_offline()
    caplog.clear()
    runtime.go_offline()
    assert "imported before go_offline" not in caplog.text


def test_go_offline_warns_when_set_too_late(monkeypatch, caplog):
    import transformers  # noqa: F401

    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    runtime.go_offline()
    assert "imported before go_offline" in caplog.text
