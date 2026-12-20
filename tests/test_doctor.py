"""Downloading the model archives."""

import hashlib
import io
import tarfile
from contextlib import contextmanager

import pytest

from fikiti import doctor


def packed(files: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:bz2") as tar:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


@pytest.fixture
def serve(monkeypatch):
    def set_body(body: bytes):
        class Response:
            headers = {"Content-Length": str(len(body))}

            def raise_for_status(self):
                pass

            def iter_bytes(self, size):
                yield from (body[i : i + size] for i in range(0, len(body), size))

        @contextmanager
        def stream(*args, **kwargs):
            yield Response()

        monkeypatch.setattr(doctor.httpx, "stream", stream)

    return set_body


def test_fetch_unpacks_the_archive_as_the_model_folder(tmp_path, serve):
    body = packed({"long-release-name/tokens.txt": b"a", "long-release-name/sub/model.onnx": b"b"})
    serve(body)
    folder = tmp_path / "models" / "voice"
    folder.mkdir(parents=True)
    (folder / "half-a-download").touch()
    doctor._fetch(doctor.Archive("Voice", "https://example.test/v", hashlib.sha256(body).hexdigest()), folder)
    assert sorted(p.name for p in folder.iterdir()) == ["sub", "tokens.txt"]
    assert [p.name for p in folder.parent.iterdir()] == ["voice"]  # nothing temporary left behind


def test_fetch_refuses_an_unexpected_file(tmp_path, serve):
    serve(packed({"x/tokens.txt": b"something else"}))
    with pytest.raises(OSError, match="incomplete or has changed"):
        doctor._fetch(doctor.Archive("Voice", "https://example.test/v", "0" * 64), tmp_path / "voice")
    assert list(tmp_path.iterdir()) == []
