import csv

import pytest

import fetch_validation_images as fvi


def _write(tmp_path, **overrides):
    row = {"folder": "real", "filename": "a.jpg", "url": "https://example.org/a.jpg", "sha1": "x",
           "licence": "CC BY 2.0", "licence_url": "", "author": "someone", "source_page": ""}
    row.update(overrides)
    path = tmp_path / "s.csv"
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    return path


def test_committed_sources_are_valid():
    rows = fvi.read_sources()
    assert len(rows) >= 6
    assert all(r["licence"].startswith(fvi.ALLOWED_LICENCES) and len(r["sha1"]) == 40 for r in rows)


@pytest.mark.parametrize("override,match", [
    ({"licence": "CC BY-NC 2.0"}, "not CC0"),
    ({"url": "http://example.org/a.jpg"}, "non-HTTPS"),
    ({"filename": "../evil.jpg"}, "unsafe"),
])
def test_invalid_sources_rejected(tmp_path, override, match):
    with pytest.raises(ValueError, match=match):
        fvi.read_sources(_write(tmp_path, **override))


def test_refuses_target_inside_repository(capsys):
    assert fvi.main(["--target", str(fvi.REPO_ROOT / "data")]) == 2


def test_rate_limit_is_retried_with_retry_after(tmp_path, monkeypatch):
    import urllib.error
    from email.message import Message

    headers = Message()
    headers["Retry-After"] = "3"
    calls, waits = [], []

    def flaky(url, path):
        calls.append(url)
        if len(calls) < 3:
            raise urllib.error.HTTPError(url, 429, "Too many requests", headers, None)
        path.write_bytes(b"ok")

    monkeypatch.setattr(fvi, "download", flaky)
    fvi.download_politely("https://example.org/a.jpg", tmp_path / "a.jpg", sleep=waits.append)
    assert len(calls) == 3 and waits == [3.0, 3.0]


def test_rate_limit_gives_up_after_retries(tmp_path, monkeypatch):
    import urllib.error

    def always_429(url, path):
        raise urllib.error.HTTPError(url, 429, "Too many requests", None, None)

    monkeypatch.setattr(fvi, "download", always_429)
    with pytest.raises(urllib.error.HTTPError):
        fvi.download_politely("https://example.org/a.jpg", tmp_path / "a.jpg", sleep=lambda s: None)
