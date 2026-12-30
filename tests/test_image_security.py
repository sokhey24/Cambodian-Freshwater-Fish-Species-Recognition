"""Tests for image upload security validation."""
import asyncio
from io import BytesIO

import pytest
from PIL import Image

from backend.app.core.config import settings
from backend.app.utils.image_security import (
    validate_and_save_dataset_image,
    validate_and_save_upload,
)


def _make_jpg_bytes() -> bytes:
    img = Image.new("RGB", (64, 64), color="red")
    buf = BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


def _make_png_bytes() -> bytes:
    img = Image.new("RGB", (64, 64), color="blue")
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class FakeUploadFile:
    def __init__(self, filename, data, content_type=None):
        self.filename = filename
        self.content_type = content_type
        self.file = BytesIO(data)

    async def read(self):
        self.file.seek(0)
        return self.file.read()


def run(coro):
    return asyncio.run(coro)


def test_valid_jpg_passes(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "STORAGE_DIR", str(tmp_path))
    data = _make_jpg_bytes()
    up = FakeUploadFile("photo.jpg", data)
    path = run(validate_and_save_upload(up))
    assert path.exists()
    assert path.suffix.lower() == ".jpg"
    assert path.name != "photo.jpg"


def test_valid_png_passes(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "STORAGE_DIR", str(tmp_path))
    data = _make_png_bytes()
    up = FakeUploadFile("photo.png", data)
    path = run(validate_and_save_upload(up))
    assert path.exists()
    assert path.suffix.lower() == ".png"


def test_txt_extension_rejected():
    from fastapi import HTTPException

    up = FakeUploadFile("doc.txt", b"hello world")
    with pytest.raises(HTTPException) as exc:
        run(validate_and_save_upload(up))
    assert exc.value.status_code == 400


def test_exe_extension_rejected():
    from fastapi import HTTPException

    up = FakeUploadFile("malware.exe", b"MZ\x00")
    with pytest.raises(HTTPException) as exc:
        run(validate_and_save_upload(up))
    assert exc.value.status_code == 400


def test_spoofed_bytes_rejected():
    from fastapi import HTTPException

    up = FakeUploadFile("fake.jpg", b"this is not an image")
    with pytest.raises(HTTPException) as exc:
        run(validate_and_save_upload(up))
    assert exc.value.status_code == 400


def test_oversized_rejected_413():
    from fastapi import HTTPException

    base = _make_jpg_bytes()
    big = base + b"\x00" * (11 * 1024 * 1024)
    up = FakeUploadFile("big.jpg", big)
    with pytest.raises(HTTPException) as exc:
        run(validate_and_save_upload(up))
    assert exc.value.status_code == 413


def test_path_traversal_filename_sanitized(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "STORAGE_DIR", str(tmp_path))
    data = _make_jpg_bytes()
    up = FakeUploadFile("../../etc/passwd.jpg", data)
    path = run(validate_and_save_upload(up))
    assert ".." not in path.name
    assert "/" not in path.name
    assert "\\" not in path.name
    assert path.exists()


def test_dataset_image_uses_requested_class_directory(tmp_path):
    upload = FakeUploadFile("photo.jpg", _make_jpg_bytes())
    target_dir = tmp_path / "raw" / "approved_class"

    path = run(validate_and_save_dataset_image(upload, target_dir))

    assert path.parent == target_dir
    assert path.exists()
    assert path.name != "photo.jpg"


def test_decompression_bomb_warning_is_rejected(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "PILLOW_MAX_IMAGE_PIXELS", 100)
    upload = FakeUploadFile("large.jpg", _make_jpg_bytes())

    from fastapi import HTTPException

    with pytest.raises(HTTPException) as exc:
        run(validate_and_save_dataset_image(upload, tmp_path))

    assert exc.value.status_code == 400
    assert not list(tmp_path.iterdir())
