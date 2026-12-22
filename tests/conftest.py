import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))


@pytest.fixture
def permissions(tmp_path, monkeypatch):
    """Write a permissions.toml in tmp and point the gates at it."""
    path = tmp_path / "permissions.toml"

    def write(licence: bool = False, customer: bool = False) -> Path:
        path.write_text(
            f'[model_licence]\nconfirmed = {str(licence).lower()}\ndate = "{"2027-01-01" if licence else ""}"\nreference = "test"\n'
            f'[customer_data]\nconfirmed = {str(customer).lower()}\ndate = "{"2027-01-02" if customer else ""}"\nreference = "test"\n'
        )
        return path

    monkeypatch.setenv("FORENSICS_PERMISSIONS", str(path))
    write()
    return write


@pytest.fixture
def no_network(monkeypatch):
    """Fail any outbound connection to a non-loopback address."""
    import socket

    real_connect = socket.socket.connect
    attempts = []

    def guarded(self, address):
        host = address[0] if isinstance(address, tuple) else address
        if isinstance(host, str) and host not in ("127.0.0.1", "::1", "localhost") and not host.startswith("/"):
            attempts.append(address)
            raise ConnectionRefusedError(f"outbound connection blocked in tests: {address}")
        return real_connect(self, address)

    monkeypatch.setattr(socket.socket, "connect", guarded)
    return attempts


def reference_dir() -> Path:
    import os

    return Path(os.environ.get("FORENSICS_REFERENCE_DIR", Path.home() / "claim-forensics-data" / "public"))


@pytest.fixture
def weights_ready():
    """Skip unless the weights are downloaded and verify."""
    from forensics import checkpoints

    results = checkpoints.verify_all()
    if not results or any(results.values()):
        pytest.skip("weights missing or failing verification; run scripts/setup_models.py")


@pytest.fixture
def dataset_tree(tmp_path):
    """Synthetic dataset: dark = genuine, bright/half-bright = AI, masks for edited."""
    import numpy as np
    from PIL import Image

    root = tmp_path / "dataset"

    def save(rel, arr):
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(arr).save(path)

    dark = np.full((520, 600, 3), 20, dtype=np.uint8)
    bright = np.full((520, 600, 3), 235, dtype=np.uint8)
    half = dark.copy()
    half[:, :300] = 255
    mask = np.zeros((520, 600), dtype=np.uint8)
    mask[:, :300] = 255
    small_mask = np.zeros((520, 600), dtype=np.uint8)
    small_mask[:10, :10] = 255
    save("original/o1.png", dark)
    save("original/o2.png", dark)
    save("synthetic/s1.png", bright)
    save("synthetic/s2.png", bright)
    save("edited/e1.png", half)
    save("edited/e2.png", half)
    save("edited/e3.png", half)
    save("benign/b1.png", dark)
    save("masks/e1.png", mask)
    save("masks/e2.png", small_mask)
    (root / "labels.csv").write_text("filename,manipulation_type\nedited/e1.png,inpaint-added-dent\ne2.png,exaggerated-scratch\n")
    return root


@pytest.fixture
def record():
    """Store measured differences in models/reports/parity.json (gitignored)."""
    import json

    from forensics import MODELS_DIR

    path = MODELS_DIR / "reports" / "parity.json"
    path.parent.mkdir(parents=True, exist_ok=True)

    def write(name: str, data: dict) -> None:
        report = json.loads(path.read_text()) if path.exists() else {}
        report[name] = data
        path.write_text(json.dumps(report, indent=2, default=float) + "\n")

    return write
