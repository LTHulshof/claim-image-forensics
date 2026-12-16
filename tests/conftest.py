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
