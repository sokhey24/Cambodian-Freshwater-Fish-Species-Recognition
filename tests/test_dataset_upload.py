"""Dataset-upload API and image-security verification."""

import asyncio
from io import BytesIO
from unittest.mock import Mock

import pytest
from fastapi import HTTPException, UploadFile
from fastapi.testclient import TestClient
from PIL import Image

from backend.app.api.routes import dataset
from backend.app.core.config import settings
from backend.app.main import app
from backend.app.utils.image_security import validate_and_save_dataset_image


@pytest.fixture
def client(monkeypatch):
    original = (
        settings.GOOGLE_SHEETS_SPREADSHEET_ID,
        settings.GOOGLE_SERVICE_ACCOUNT_FILE,
        settings.GOOGLE_SERVICE_ACCOUNT_JSON,
    )
    monkeypatch.setattr(settings, "GOOGLE_SHEETS_SPREADSHEET_ID", None)
    monkeypatch.setattr(settings, "GOOGLE_SERVICE_ACCOUNT_FILE", None)
    monkeypatch.setattr(settings, "GOOGLE_SERVICE_ACCOUNT_JSON", None)
    try:
        with TestClient(app) as test_client:
            yield test_client
    finally:
        (
            settings.GOOGLE_SHEETS_SPREADSHEET_ID,
            settings.GOOGLE_SERVICE_ACCOUNT_FILE,
            settings.GOOGLE_SERVICE_ACCOUNT_JSON,
        ) = original


def _image_bytes(color: str) -> bytes:
    image = Image.new("RGB", (48, 48), color=color)
    buffer = BytesIO()
    image.save(buffer, format="JPEG")
    return buffer.getvalue()


def test_multi_image_upload_saves_to_class_folder_and_upserts_sheets(
    client,
    monkeypatch,
    tmp_path,
):
    monkeypatch.setattr(settings, "DATA_DIR", str(tmp_path / "dataset"))
    species = client.app.state.model_registry.species[0]
    sheets = client.app.state.google_sheets
    upsert = Mock()
    monkeypatch.setattr(sheets, "get_species_metadata", Mock(return_value=[]))
    monkeypatch.setattr(sheets, "upsert_species_info", upsert)
    monkeypatch.setattr(sheets, "append_system_log", Mock())

    response = client.post(
        "/api/dataset/upload",
        data={
            "class_name": species["class_name"],
            "khmer_name": "ត្រី",
            "habitat": "Freshwater",
            "source": "QA field collection",
        },
        files=[
            ("files", ("sample-a.jpg", _image_bytes("red"), "image/jpeg")),
            ("files", ("sample-b.jpg", _image_bytes("blue"), "image/jpeg")),
        ],
    )

    destination = settings.data_dir_path / "raw" / species["class_name"]
    saved_files = list(destination.glob("*.jpg"))
    assert response.status_code == 200
    assert response.json()["saved_count"] == 2
    assert response.json()["rejected_files"] == []
    assert len(saved_files) == 2
    assert all(path.name not in {"sample-a.jpg", "sample-b.jpg"} for path in saved_files)
    upsert.assert_called_once()
    assert upsert.call_args.args[0]["class_id"] == species["class_id"]
    assert upsert.call_args.args[0]["khmer_name"] == "ត្រី"
    assert "QA field collection" in upsert.call_args.args[0]["notes"]


def test_dataset_upload_rejects_invalid_class_name_with_400(client):
    response = client.post(
        "/api/dataset/upload",
        data={"class_name": "not_an_approved_fish"},
        files=[("files", ("sample.jpg", _image_bytes("red"), "image/jpeg"))],
    )

    assert response.status_code == 400


def test_dataset_image_validator_rejects_spoofed_non_image_with_400(tmp_path):
    upload = UploadFile(filename="spoof.jpg", file=BytesIO(b"not an image"))

    with pytest.raises(HTTPException) as error:
        asyncio.run(validate_and_save_dataset_image(upload, tmp_path / "class"))

    assert error.value.status_code == 400
    assert not (tmp_path / "class").exists()


def test_dataset_image_validator_rejects_oversized_file_with_413(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "MAX_UPLOAD_MB", 1)
    upload = UploadFile(
        filename="oversized.jpg",
        file=BytesIO(b"x" * (1024 * 1024 + 1)),
    )

    with pytest.raises(HTTPException) as error:
        asyncio.run(validate_and_save_dataset_image(upload, tmp_path / "class"))

    assert error.value.status_code == 413
    assert not (tmp_path / "class").exists()
