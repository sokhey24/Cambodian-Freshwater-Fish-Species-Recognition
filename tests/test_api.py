"""API endpoint contract tests via TestClient."""
import json
from io import BytesIO
from pathlib import Path

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from PIL import Image

from backend.app.api.routes import dataset, prediction
from backend.app.core.config import settings
from backend.app.main import app


@pytest.fixture(scope="module")
def client():
    google_settings = (
        settings.GOOGLE_SHEETS_SPREADSHEET_ID,
        settings.GOOGLE_SERVICE_ACCOUNT_FILE,
        settings.GOOGLE_SERVICE_ACCOUNT_JSON,
    )
    settings.GOOGLE_SHEETS_SPREADSHEET_ID = None
    settings.GOOGLE_SERVICE_ACCOUNT_FILE = None
    settings.GOOGLE_SERVICE_ACCOUNT_JSON = None
    try:
        with TestClient(app) as test_client:
            yield test_client
    finally:
        (
            settings.GOOGLE_SHEETS_SPREADSHEET_ID,
            settings.GOOGLE_SERVICE_ACCOUNT_FILE,
            settings.GOOGLE_SERVICE_ACCOUNT_JSON,
        ) = google_settings


def _make_jpg_bytes() -> bytes:
    img = Image.new("RGB", (64, 64), color="green")
    buf = BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"
    assert r.json()["google_sheets"] == "disabled"
    diagnostics = r.json()["runtime_diagnostics"]
    assert diagnostics["python_executable"]
    assert diagnostics["google_sheets_status"] == "disabled"
    assert set(diagnostics["dependencies"]) == {
        "torch",
        "torchvision",
        "ultralytics",
        "googleapiclient",
        "cuda_available",
    }
    assert diagnostics["missing_dependencies"] == [
        package
        for package in ("torch", "torchvision", "ultralytics", "googleapiclient")
        if not diagnostics["dependencies"][package]
    ]


def test_health_runtime_diagnostics_do_not_leak_sheets_secrets(client, monkeypatch):
    sheets = client.app.state.google_sheets
    monkeypatch.setattr(sheets, "_status", "error")
    monkeypatch.setattr(sheets, "_error", "private_key=health-test-secret")

    response = client.get("/api/health")

    assert response.status_code == 200
    body = response.json()
    diagnostics = body["runtime_diagnostics"]
    assert isinstance(diagnostics["dependencies"], dict)
    assert isinstance(diagnostics["missing_dependencies"], list)
    assert diagnostics["google_sheets_status"] == (
        "error: Google Sheets initialization failed."
    )
    assert "health-test-secret" not in response.text


def test_health_sanitizes_unrecognized_sheets_error():
    from backend.app.api.routes.health import _safe_sheets_error

    safe_error = _safe_sheets_error("private_key=do-not-expose")
    assert safe_error == "Google Sheets initialization failed."
    assert "do-not-expose" not in safe_error


def test_species_returns_five_classes(client):
    r = client.get("/api/species")
    assert r.status_code == 200
    data = r.json()
    assert len(data) == 5
    names = {c["class_name"] for c in data}
    assert "anabas_testudineus" in names


def test_species_detail(client):
    r = client.get("/api/species/0")
    assert r.status_code == 200
    assert r.json()["class_name"] == "anabas_testudineus"
    assert client.get("/api/species/5").status_code == 404


def test_species_card_photo_upload_and_retrieval(client, monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(settings, "STORAGE_DIR", "storage")
    species = client.app.state.model_registry.species[0]

    upload = client.post(
        f"/api/species/{species['class_id']}/image",
        files={"image": ("fish.jpg", _make_jpg_bytes(), "image/jpeg")},
    )

    assert upload.status_code == 200
    image_url = upload.json()["image_url"]
    assert image_url == f"/api/species/{species['class_id']}/image"

    species_response = client.get(f"/api/species/{species['class_id']}")
    assert species_response.status_code == 200
    assert species_response.json()["image_url"] == image_url

    image_response = client.get(image_url)
    assert image_response.status_code == 200
    assert image_response.headers["content-type"].startswith("image/jpeg")
    assert Image.open(BytesIO(image_response.content)).format == "JPEG"


def test_dataset_stats(client):
    r = client.get("/api/dataset/stats")
    assert r.status_code == 200
    body = r.json()
    assert "source" in body
    assert "total_images" in body
    assert len(body["per_class"]) == 5
    assert isinstance(body["ready_for_training"], bool)


def test_dataset_stats_counts_every_approved_class_live(client, monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "DATA_DIR", str(tmp_path / "dataset"))
    class_names = [item["class_name"] for item in client.app.state.model_registry.species]
    raw_dir = settings.data_dir_path / "raw"
    for index, class_name in enumerate(class_names):
        class_dir = raw_dir / class_name
        class_dir.mkdir(parents=True)
        count = 10 if index < 4 else 9
        for image_index in range(count):
            (class_dir / f"{image_index}.jpg").write_bytes(b"image")

    response = client.get("/api/dataset/stats")
    assert response.status_code == 200
    assert response.json()["per_class"] == {
        **{class_name: 10 for class_name in class_names[:4]},
        class_names[4]: 9,
    }
    assert response.json()["ready_for_training"] is False

    (raw_dir / class_names[4] / "9.png").write_bytes(b"image")
    assert client.get("/api/dataset/stats").json()["ready_for_training"] is True


def test_dataset_upload_validates_class_saves_images_and_reports_sheets(client, monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "DATA_DIR", str(tmp_path / "dataset"))
    class_info = client.app.state.model_registry.species[0]
    saved_metadata = []
    saved_logs = []
    existing_metadata = [
        {
            "class_id": str(class_info["class_id"]),
            "khmer_name": "existing",
            "habitat": "Existing habitat",
            "description": "Existing description",
            "notes": "Existing notes",
        }
    ]

    async def save_image(upload_file, target_dir):
        if upload_file.filename == "bad.txt":
            raise HTTPException(status_code=400, detail="Invalid file extension.")
        directory = Path(target_dir)
        directory.mkdir(parents=True, exist_ok=True)
        destination = directory / f"stored-{len(saved_metadata)}-{upload_file.filename}"
        destination.write_bytes(await upload_file.read())
        return destination

    sheets = client.app.state.google_sheets
    monkeypatch.setattr(dataset, "validate_and_save_dataset_image", save_image)
    monkeypatch.setattr(sheets, "get_species_metadata", lambda: existing_metadata)
    monkeypatch.setattr(sheets, "upsert_species_info", lambda value: saved_metadata.append(value))
    monkeypatch.setattr(sheets, "append_system_log", lambda *args: saved_logs.append(args))

    response = client.post(
        "/api/dataset/upload",
        data={
            "class_name": class_info["class_name"],
            "khmer_name": "ត្រី",
            "source": "field survey",
            "license": "CC BY 4.0",
            "location": "Tonle Sap",
        },
        files=[
            ("files", ("ok.jpg", _make_jpg_bytes(), "image/jpeg")),
            ("files", ("bad.txt", b"no image", "text/plain")),
        ],
    )

    assert response.status_code == 200
    body = response.json()
    assert body["saved_count"] == 1
    assert body["rejected_files"] == [
        {"filename": "bad.txt", "reason": "Invalid file extension."}
    ]
    assert body["metadata_saved"] is True
    assert body["system_log_saved"] is True
    assert body["per_class"][class_info["class_name"]] == 1
    assert "Dataset provenance" in saved_metadata[0]["notes"]
    assert "Existing notes" in saved_metadata[0]["notes"]
    assert saved_metadata[0]["habitat"] == "Existing habitat"
    assert saved_metadata[0]["description"] == "Existing description"
    assert saved_logs[0][1] == "dataset_upload_batch"


def test_dataset_upload_rejects_unapproved_class(client):
    response = client.post(
        "/api/dataset/upload",
        data={"class_name": "unapproved_fish"},
        files=[("files", ("photo.jpg", _make_jpg_bytes(), "image/jpeg"))],
    )
    assert response.status_code == 400


def test_species_metadata_put_and_read_merge(client, monkeypatch):
    class_info = client.app.state.model_registry.species[0]
    rows = []
    logs = []

    def upsert(payload):
        row = {**payload, "class_id": str(payload["class_id"])}
        rows[:] = [row]
        return row

    sheets = client.app.state.google_sheets
    monkeypatch.setattr(sheets, "get_species_metadata", lambda: list(rows))
    monkeypatch.setattr(sheets, "upsert_species_info", upsert)
    monkeypatch.setattr(sheets, "append_system_log", lambda *args: logs.append(args))

    response = client.put(
        f"/api/species/{class_info['class_id']}",
        json={"khmer_name": "ត្រី", "habitat": "Freshwater"},
    )
    assert response.status_code == 200
    assert response.json()["khmer_name"] == "ត្រី"
    assert response.json()["family"] == class_info["taxonomy"]["family"]
    assert logs[0][1] == "species_metadata_updated"

    detail = client.get(f"/api/species/{class_info['class_id']}")
    assert detail.status_code == 200
    assert detail.json()["habitat"] == "Freshwater"
    assert detail.json()["khmer_name_status"] == "available"


def test_models(client):
    r = client.get("/api/models")
    assert r.status_code == 200
    data = r.json()
    assert len(data) == 3
    assert {m["id"] for m in data} == {"mobilenetv2", "yolov8", "yolo26"}


def test_openapi_documents_stage_endpoints(client):
    paths = client.get("/openapi.json").json()["paths"]
    assert {
        "/api/recognition/predict",
        "/api/species",
        "/api/species/{species_id}",
        "/api/models",
        "/api/models/comparison",
        "/api/dashboard/statistics",
        "/api/health",
        "/api/training/start",
        "/api/training/status/{job_id}",
        "/api/training/jobs",
        "/api/training/cancel/{job_id}",
    }.issubset(paths)


def test_training_status_unknown_job_returns_404(client):
    response = client.get("/api/training/status/missing-job")
    assert response.status_code == 404


def test_training_start_rejects_dataset_below_minimum(client, monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "DATA_DIR", str(tmp_path / "dataset"))
    response = client.post(
        "/api/training/start",
        json={"model_id": "mobilenetv2"},
    )
    assert response.status_code == 400
    assert "anabas_testudineus: 0/10" in response.json()["detail"]


@pytest.mark.parametrize(
    "payload",
    [
        {"model_id": "other"},
        {"model_id": "mobilenetv2", "epochs": 0},
        {"model_id": "mobilenetv2", "epochs": 101},
        {"model_id": "mobilenetv2", "batch_size": 3},
        {"model_id": "mobilenetv2", "img_size": 127},
    ],
)
def test_training_start_rejects_invalid_options(client, payload):
    response = client.post("/api/training/start", json=payload)
    assert response.status_code == 422


def test_model_comparison(client, monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "RESULTS_DIR", str(tmp_path / "empty-results"))
    r = client.get("/api/models/comparison")
    assert r.status_code == 200
    assert r.json()["source"] == "local_metrics"
    assert r.json()["models"] == []


def test_dashboard_statistics(client, monkeypatch):
    class FakeExcelDB:
        def read_history(self):
            return [
                {"model_id": "mobilenetv2", "species": "Anabas testudineus"},
                {"model_id": "mobilenetv2", "species": "Anabas testudineus"},
            ]

    monkeypatch.setattr("backend.app.api.routes.dashboard.ExcelDB", FakeExcelDB)
    r = client.get("/api/dashboard/statistics")
    assert r.status_code == 200
    assert r.json() == {
        "source": "excel_fallback",
        "total_predictions": 2,
        "predictions_by_model": {"mobilenetv2": 2},
        "predictions_by_species": {"Anabas testudineus": 2},
    }


def test_history(client):
    r = client.get("/api/history")
    assert r.status_code == 200
    assert isinstance(r.json(), list)


def test_config(client):
    r = client.get("/api/config")
    assert r.status_code == 200
    assert isinstance(r.json(), dict)


def test_predict_untrained_model_returns_503(client, monkeypatch, tmp_path):
    class _UntrainedPredictor:
        def predict(self, _image_path, _top_k):
            return {
                "status": "not_trained",
                "error": "model_not_trained",
                "message": "No valid trained checkpoint is available.",
                "predictions": [],
            }

    async def save_upload(_upload):
        return tmp_path / "test.jpg"

    monkeypatch.setattr(prediction, "validate_and_save_upload", save_upload)
    monkeypatch.setattr(
        client.app.state.model_registry,
        "get",
        lambda _model_id: _UntrainedPredictor(),
    )
    data = _make_jpg_bytes()
    r = client.post(
        "/api/recognition/predict",
        data={"model_id": "mobilenetv2"},
        files={"image": ("test.jpg", data, "image/jpeg")},
    )
    assert r.status_code == 503
    # Honest not-trained signal: must not fabricate a result.
    assert "checkpoint" in r.json()["detail"].lower()


def test_prediction_enriches_khmer_names_from_sheets_then_class_map(
    client,
    monkeypatch,
    tmp_path,
):
    class _Predictor:
        def predict(self, _image_path, _top_k):
            return {
                "status": "success",
                "predictions": [
                    {
                        "class_id": 0,
                        "class_name": "anabas_testudineus",
                        "scientific_name": "Anabas testudineus",
                        "confidence": 0.9,
                    },
                    {
                        "class_id": 1,
                        "class_name": "barbonymus_gonionotus",
                        "scientific_name": "Barbonymus gonionotus",
                        "confidence": 0.1,
                    },
                ],
            }

    async def save_upload(_upload):
        return tmp_path / "test.jpg"

    registry = client.app.state.model_registry
    monkeypatch.setattr(registry, "get", lambda _model_id: _Predictor())
    monkeypatch.setattr(prediction, "validate_and_save_upload", save_upload)

    sheets = client.app.state.google_sheets
    monkeypatch.setattr(sheets, "_status", "ready")
    monkeypatch.setattr(
        sheets,
        "get_species_metadata",
        lambda: [
            {"class_id": "0", "khmer_name": "ត្រីកែសម្រួល"},
            {"class_id": "1", "khmer_name": ""},
        ],
    )
    saved_history = []
    monkeypatch.setattr(
        sheets,
        "append_prediction_history",
        lambda payload: saved_history.append(payload),
    )
    monkeypatch.setattr(sheets, "append_system_log", lambda *_args: None)

    response = client.post(
        "/api/recognition/predict",
        data={"model_id": "mobilenetv2", "top_k": "2"},
        files={"image": ("test.jpg", b"test", "image/jpeg")},
    )

    assert response.status_code == 200
    predictions = response.json()["predictions"]
    assert all("khmer_name" in item for item in predictions)
    assert predictions[0]["khmer_name"] == "ត្រីកែសម្រួល"
    assert predictions[1]["khmer_name"] == "ត្រីឆ្ពិន"
    assert json.loads(saved_history[0]["top_k_json"])[0]["khmer_name"] == "ត្រីកែសម្រួល"

    monkeypatch.setattr(sheets, "_status", "disabled")
    response = client.post(
        "/api/recognition/predict",
        data={"model_id": "mobilenetv2", "top_k": "2"},
        files={"image": ("test.jpg", b"test", "image/jpeg")},
    )
    assert response.status_code == 200
    fallback_predictions = response.json()["predictions"]
    assert all("khmer_name" in item for item in fallback_predictions)
    assert [item["khmer_name"] for item in fallback_predictions] == [
        "ត្រីក្រាញ់",
        "ត្រីឆ្ពិន",
    ]


def test_predict_invalid_extension_returns_400(client):
    r = client.post(
        "/api/predict",
        data={"model_id": "mobilenetv2"},
        files={"image": ("note.txt", b"hello", "text/plain")},
    )
    assert r.status_code == 400


def test_predict_spoofed_bytes_return_400(client):
    r = client.post(
        "/api/predict",
        data={"model_id": "mobilenetv2"},
        files={"image": ("fake.jpg", b"not an image", "image/jpeg")},
    )
    assert r.status_code == 400
