"""Two independent permission gates, read from the gitignored permissions.toml.

- model_licence: usage permission for the unlicensed upstream code and weights,
  confirmed by the authors.
- customer_data: permission to process customer photographs with these models.

Test images (source 'public') need no gate. Customer photographs (source
'customer') need both gates.

The file is edited only by the user.
"""
from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass
from pathlib import Path

from forensics import REPO_ROOT

MODEL_LICENCE = "model_licence"
CUSTOMER_DATA = "customer_data"


class GateClosed(PermissionError):
    """Raised when an action needs a permission that is not confirmed."""


@dataclass(frozen=True)
class Gate:
    name: str
    confirmed: bool
    date: str = ""
    reference: str = ""

    @property
    def status(self) -> str:
        if self.confirmed:
            return f"confirmed {self.date} ({self.reference})".strip()
        return "not confirmed"


def permissions_path() -> Path:
    return Path(os.environ.get("FORENSICS_PERMISSIONS", REPO_ROOT / "permissions.toml"))


def read_gate(name: str, path: Path | None = None) -> Gate:
    path = path or permissions_path()
    if not path.exists():
        return Gate(name, False)
    with path.open("rb") as fh:
        data = tomllib.load(fh)
    section = data.get(name, {})
    confirmed = section.get("confirmed") is True and bool(str(section.get("date", "")).strip())
    return Gate(name, confirmed, str(section.get("date", "")), str(section.get("reference", "")))


def licence_confirmed(path: Path | None = None) -> bool:
    return read_gate(MODEL_LICENCE, path).confirmed


def customer_data_confirmed(path: Path | None = None) -> bool:
    return read_gate(CUSTOMER_DATA, path).confirmed


def require(name: str, path: Path | None = None) -> Gate:
    gate = read_gate(name, path)
    if not gate.confirmed:
        what = {
            MODEL_LICENCE: "Model usage permission is not confirmed",
            CUSTOMER_DATA: "Permission to process customer data is not confirmed",
        }.get(name, f"Permission '{name}' is not confirmed")
        raise GateClosed(f"{what}. Set [{name}] confirmed = true and a date in {permissions_path().name}.")
    return gate


def require_for_source(source: str, path: Path | None = None) -> None:
    """Source 'public' (test images) needs no gate; 'customer' needs both gates."""
    if source not in ("public", "customer"):
        raise ValueError("source must be 'public' or 'customer'")
    if source == "customer":
        require(MODEL_LICENCE, path)
        require(CUSTOMER_DATA, path)
