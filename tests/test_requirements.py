"""The Linux CUDA requirement set may differ from the approved set only in torch and torchvision."""
from conftest import REPO

CUDA_ONLY = {"torch": "2.14.1+cu126", "torchvision": "0.29.1+cu126"}


def _pins(name: str) -> dict[str, str]:
    pins = {}
    for line in (REPO / name).read_text().splitlines():
        line = line.split("#")[0].strip()
        if line:
            package, _, version = line.partition("==")
            assert version, f"{name}: '{line}' is not an exact pin"
            pins[package.lower()] = version
    return pins


def test_cuda_requirements_differ_only_in_torch():
    base, cuda = _pins("requirements.txt"), _pins("requirements-linux-cuda.txt")
    assert {k: v for k, v in cuda.items() if k not in CUDA_ONLY} == {k: v for k, v in base.items() if k not in CUDA_ONLY}
    assert {k: cuda[k] for k in CUDA_ONLY} == CUDA_ONLY
