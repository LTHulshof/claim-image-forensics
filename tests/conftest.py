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
    """Skip unless the licence gate is open and the weights verify."""
    from forensics import checkpoints, gates

    if not gates.licence_confirmed():
        pytest.skip("licence gate closed: model usage permission not confirmed")
    results = checkpoints.verify_all()
    if not results or any(results.values()):
        pytest.skip("weights missing or failing verification; run scripts/setup_models.py")
