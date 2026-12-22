import pytest

from forensics import gates


def test_missing_file_means_closed(tmp_path, monkeypatch):
    monkeypatch.setenv("FORENSICS_PERMISSIONS", str(tmp_path / "absent.toml"))
    assert not gates.licence_confirmed()
    assert not gates.customer_data_confirmed()


def test_gates_are_independent(permissions):
    permissions(licence=True, customer=False)
    assert gates.licence_confirmed()
    assert not gates.customer_data_confirmed()
    permissions(licence=False, customer=True)
    assert not gates.licence_confirmed()
    assert gates.customer_data_confirmed()


def test_confirmed_without_date_stays_closed(tmp_path, monkeypatch):
    path = tmp_path / "p.toml"
    path.write_text('[model_licence]\nconfirmed = true\ndate = ""\n')
    monkeypatch.setenv("FORENSICS_PERMISSIONS", str(path))
    assert not gates.licence_confirmed()


def test_require_raises_with_hint(permissions):
    with pytest.raises(gates.GateClosed, match="permissions.toml"):
        gates.require(gates.MODEL_LICENCE)


def test_public_source_needs_no_gate(permissions):
    gates.require_for_source("public")


def test_customer_source_needs_both_gates(permissions):
    permissions(licence=True, customer=False)
    with pytest.raises(gates.GateClosed, match="customer data"):
        gates.require_for_source("customer")
    permissions(licence=False, customer=True)
    with pytest.raises(gates.GateClosed, match="Model usage"):
        gates.require_for_source("customer")
    permissions(licence=True, customer=True)
    gates.require_for_source("customer")


def test_unknown_source_rejected(permissions):
    with pytest.raises(ValueError):
        gates.require_for_source("internet")
