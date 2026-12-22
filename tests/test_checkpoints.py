import argparse
import pickle

import pytest
import torch

from forensics import checkpoints
from forensics.checkpoints import IntegrityError


def _register(models_dir, rel, path):
    manifest = checkpoints.load_manifest(models_dir)
    manifest[rel] = {"size": path.stat().st_size, "sha256": checkpoints.sha256_file(path)}
    checkpoints.save_manifest(manifest, models_dir)


def test_safe_load_of_verified_tensor_checkpoint(tmp_path):
    path = tmp_path / "ok.pth"
    torch.save({"model_state_dict": {"w": torch.ones(2)}}, path)
    _register(tmp_path, "ok.pth", path)
    loaded = checkpoints.safe_torch_load(path, models_dir=tmp_path)
    assert torch.equal(loaded["model_state_dict"]["w"], torch.ones(2))


def test_tampered_file_is_refused_before_loading(tmp_path):
    path = tmp_path / "ok.pth"
    torch.save({"w": torch.ones(2)}, path)
    _register(tmp_path, "ok.pth", path)
    torch.save({"w": torch.zeros(2)}, path)
    with pytest.raises(IntegrityError, match="mismatch"):
        checkpoints.safe_torch_load(path, models_dir=tmp_path)


def test_unregistered_file_is_refused(tmp_path):
    path = tmp_path / "x.pth"
    torch.save({"w": torch.ones(1)}, path)
    with pytest.raises(IntegrityError, match="no manifest entry"):
        checkpoints.safe_torch_load(path, models_dir=tmp_path)


class Evil:
    def __reduce__(self):
        return (print, ("pwned",))


def test_arbitrary_pickled_object_is_refused(tmp_path):
    path = tmp_path / "evil.pth"
    torch.save({"w": torch.ones(1), "x": Evil()}, path)
    _register(tmp_path, "evil.pth", path)
    with pytest.raises(pickle.UnpicklingError):
        checkpoints.safe_torch_load(path, models_dir=tmp_path)


def test_explicitly_allowed_type_loads(tmp_path):
    path = tmp_path / "args.pth"
    torch.save({"w": torch.ones(1), "args": argparse.Namespace(lr=0.1)}, path)
    _register(tmp_path, "args.pth", path)
    with pytest.raises(pickle.UnpicklingError):
        checkpoints.safe_torch_load(path, models_dir=tmp_path)
    loaded = checkpoints.safe_torch_load(path, models_dir=tmp_path, allowed_globals=[argparse.Namespace])
    assert loaded["args"].lr == 0.1


def test_verify_all_reports_missing(tmp_path):
    checkpoints.save_manifest({"gone.pth": {"size": 1, "sha256": "x"}}, tmp_path)
    assert "missing" in checkpoints.verify_all(tmp_path)["gone.pth"]
