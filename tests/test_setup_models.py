import hashlib
import io
import zipfile

import pytest

import setup_models
from forensics.checkpoints import IntegrityError

PAYLOAD = bytes(range(256)) * 40


class FakeResponse(io.BytesIO):
    def __init__(self, data, status):
        super().__init__(data)
        self.status = status

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


@pytest.fixture
def fake_http(monkeypatch):
    seen = []

    def urlopen(request, timeout):
        seen.append(request)
        header = request.get_header("Range")
        if header:
            start = int(header.split("=")[1].rstrip("-"))
            return FakeResponse(PAYLOAD[start:], 206)
        return FakeResponse(PAYLOAD, 200)

    monkeypatch.setattr(setup_models.urllib.request, "urlopen", urlopen)
    return seen


def test_download_resumes_from_part_file(tmp_path, fake_http):
    target = tmp_path / "w.bin"
    (tmp_path / "w.bin.part").write_bytes(PAYLOAD[:1000])
    setup_models.download("https://example.org/w.bin", target, len(PAYLOAD))
    assert target.read_bytes() == PAYLOAD
    assert fake_http[0].get_header("Range") == "bytes=1000-"


def test_download_refuses_plain_http(tmp_path):
    with pytest.raises(ValueError, match="non-HTTPS"):
        setup_models.download("http://example.org/w.bin", tmp_path / "w.bin")


def test_fetch_weight_checks_published_hash(tmp_path, fake_http):
    good = setup_models.WeightFile("a/w.bin", "https://example.org/w", len(PAYLOAD),
                                   hashlib.sha256(PAYLOAD).hexdigest(), "test")
    manifest = {}
    setup_models.fetch_weight(good, tmp_path, manifest)
    assert manifest["a/w.bin"]["sha256_source"] == "published"

    bad = setup_models.WeightFile("b/w.bin", "https://example.org/w", len(PAYLOAD), "0" * 64, "test")
    with pytest.raises(IntegrityError, match="SHA-256"):
        setup_models.fetch_weight(bad, tmp_path, {})
    assert not (tmp_path / "b/w.bin").exists()


def test_fetch_weight_records_hash_when_none_published(tmp_path, fake_http):
    weight = setup_models.WeightFile("c/w.bin", "https://example.org/w", None, None, "test")
    manifest = {}
    setup_models.fetch_weight(weight, tmp_path, manifest)
    assert manifest["c/w.bin"]["sha256"] == hashlib.sha256(PAYLOAD).hexdigest()
    assert manifest["c/w.bin"]["sha256_source"] == "recorded at first download"


def test_download_weights_needs_no_gate_and_reports_problems(tmp_path, permissions, fake_http, monkeypatch):
    good = setup_models.WeightFile("a/w.bin", "https://example.org/w", len(PAYLOAD),
                                   hashlib.sha256(PAYLOAD).hexdigest(), "test")
    bad = setup_models.WeightFile("b/w.bin", "https://example.org/w", len(PAYLOAD), "0" * 64, "test")
    monkeypatch.setattr(setup_models, "WEIGHTS", (good, bad))
    monkeypatch.setattr(setup_models, "fetch_dinolizer", lambda models_dir, manifest: None)
    problems = setup_models.download_weights(tmp_path)
    assert (tmp_path / "a/w.bin").exists()
    assert len(problems) == 1 and problems[0].startswith("b/w.bin")
    assert "a/w.bin" in setup_models.load_manifest(tmp_path)


def _zip(tmp_path, name, data=b"x"):
    path = tmp_path / "a.zip"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr(name, data)
    return path


def test_safe_extract_extracts_normal_files(tmp_path):
    out = setup_models.safe_extract(_zip(tmp_path, "weights/model.pth"), tmp_path / "out")
    assert [p.name for p in out] == ["model.pth"]


@pytest.mark.parametrize("name", ["../evil.txt", "/abs/evil.txt", "a/../../evil.txt"])
def test_safe_extract_refuses_path_traversal(tmp_path, name):
    with pytest.raises(IntegrityError, match="unsafe"):
        setup_models.safe_extract(_zip(tmp_path, name), tmp_path / "out")
    assert not (tmp_path / "evil.txt").exists()
