"""API-level tests for background training lifecycle and concurrency."""

import io
import json
import threading
import time

import pytest
from fastapi.testclient import TestClient

from backend.app.core.config import settings
from backend.app.main import app
from backend.app.services import training_service


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "GOOGLE_SHEETS_SPREADSHEET_ID", None)
    monkeypatch.setattr(settings, "GOOGLE_SERVICE_ACCOUNT_FILE", None)
    monkeypatch.setattr(settings, "GOOGLE_SERVICE_ACCOUNT_JSON", None)
    monkeypatch.setattr(settings, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(settings, "DATA_DIR", "dataset")
    monkeypatch.setattr(settings, "RESULTS_DIR", "results")
    with TestClient(app) as test_client:
        yield test_client


def _seed_ready_dataset(client):
    names = [item["class_name"] for item in client.app.state.model_registry.species]
    raw_dir = settings.data_dir_path / "raw"
    for name in names:
        class_dir = raw_dir / name
        class_dir.mkdir(parents=True)
        for index in range(10):
            (class_dir / f"{index}.jpg").write_bytes(b"test image")


def _metrics(model_id):
    return {
        "model_id": model_id,
        "accuracy": 0.9,
        "precision": 0.85,
        "recall": 0.8,
        "f1_score": 0.82,
        "inference_latency_ms_per_image": 12.5,
        "test_samples": 20,
        "test_split_sha256": "a" * 64,
    }


class _Process:
    def __init__(self, *, gate=None, started=None, returncode=0, output=""):
        self.returncode = None if gate is not None else returncode
        self.stdout = io.StringIO(output)
        self._gate = gate
        if started is not None:
            started.set()

    def wait(self):
        if self._gate is not None:
            self._gate.wait(timeout=5)
            if self.returncode is None:
                self.returncode = 0
        return self.returncode

    def poll(self):
        return self.returncode

    def terminate(self):
        self.returncode = -15
        if self._gate is not None:
            self._gate.set()


class _BlockingOutput:
    def __init__(self, gate, started):
        self._gate = gate
        self._started = started

    def __iter__(self):
        self._started.set()
        self._gate.wait(timeout=5)
        return iter(())


def _install_fake_pipeline(
    monkeypatch,
    client,
    *,
    gate=None,
    started=None,
    failure_script=None,
    failure_output="[ERROR] mocked subprocess failure",
):
    calls = []

    class ProcessWithBlockingOutput(_Process):
        def __init__(self, blocking=False, returncode=0, output=""):
            super().__init__(
                gate=gate if blocking else None,
                returncode=returncode,
                output=output,
            )
            if blocking:
                self.stdout = _BlockingOutput(gate, started)

    def fake_popen(command, **kwargs):
        calls.append(command)
        script = command[2]
        failing = failure_script is not None and script.endswith(failure_script)
        if script.endswith("evaluate.py"):
            model_id = command[command.index("--model") + 1]
            metrics_dir = settings.metrics_dir_path
            metrics_dir.mkdir(parents=True, exist_ok=True)
            (metrics_dir / f"{model_id}.json").write_text(
                json.dumps(_metrics(model_id)),
                encoding="utf-8",
            )
        return ProcessWithBlockingOutput(
            blocking=len(calls) == 1 and gate is not None,
            returncode=1 if failing else 0,
            output=failure_output + "\n" if failing else "",
        )

    monkeypatch.setattr(training_service.subprocess, "Popen", fake_popen)
    registry = client.app.state.model_registry
    monkeypatch.setattr(registry, "reload_model", lambda model_id: True)
    sheets = client.app.state.google_sheets
    monkeypatch.setattr(sheets, "append_model_result", lambda _payload: None)
    monkeypatch.setattr(sheets, "append_system_log", lambda *_args: None)
    return calls


def _wait_for_terminal_status(client, job_id):
    for _ in range(250):
        response = client.get(f"/api/training/status/{job_id}")
        assert response.status_code == 200
        status = response.json()
        if status["status"] in {"succeeded", "failed", "cancelled"}:
            return status
        time.sleep(0.01)
    pytest.fail("Training job did not reach a terminal state.")


def test_training_api_rejects_insufficient_dataset_with_400(client):
    response = client.post(
        "/api/training/start",
        json={"model_id": "mobilenetv2"},
    )

    assert response.status_code == 400
    assert "anabas_testudineus: 0/10" in response.json()["detail"]


@pytest.mark.parametrize(
    "overrides",
    [
        {"epochs": 0},
        {"epochs": 101},
        {"batch_size": 3},
        {"batch_size": 33},
        {"img_size": 127},
        {"img_size": 513},
    ],
)
def test_training_api_rejects_invalid_hyperparameters_with_422(client, overrides):
    response = client.post(
        "/api/training/start",
        json={"model_id": "mobilenetv2", **overrides},
    )

    assert response.status_code == 422


def test_training_api_reports_mocked_background_job_transitions(
    client,
    monkeypatch,
):
    _seed_ready_dataset(client)
    gate = threading.Event()
    process_started = threading.Event()
    commands = _install_fake_pipeline(
        monkeypatch,
        client,
        gate=gate,
        started=process_started,
    )

    started = client.post(
        "/api/training/start",
        json={
            "model_id": "mobilenetv2",
            "epochs": 2,
            "batch_size": 8,
            "img_size": 192,
            "use_amp": True,
        },
    )
    assert started.status_code == 202
    job_id = started.json()["job_id"]
    assert process_started.wait(timeout=2)

    running = client.get(f"/api/training/status/{job_id}").json()
    assert running["status"] in {"running", "queued"}
    assert running["current_step"] in {"Validating and deduplicating", "Queued"}

    gate.set()
    complete = _wait_for_terminal_status(client, job_id)

    assert complete["status"] == "succeeded"
    assert complete["progress_percent"] == 100
    assert complete["metrics"]["model_id"] == "mobilenetv2"
    assert len(commands) == 4
    assert all(isinstance(command, list) for command in commands)


def test_training_api_persists_metrics_before_reload_failure(
    client,
    monkeypatch,
):
    _seed_ready_dataset(client)
    _install_fake_pipeline(monkeypatch, client)
    persistence_order = []
    persisted_results = []

    sheets = client.app.state.google_sheets

    def persist_result(payload):
        persistence_order.append("persist")
        persisted_results.append(payload)

    monkeypatch.setattr(sheets, "append_model_result", persist_result)

    def fail_reload(model_id):
        assert model_id == "mobilenetv2"
        persistence_order.append("reload")
        raise RuntimeError("No module named 'torch'")

    monkeypatch.setattr(client.app.state.model_registry, "reload_model", fail_reload)

    started = client.post(
        "/api/training/start",
        json={
            "model_id": "mobilenetv2",
            "epochs": 2,
            "batch_size": 8,
            "img_size": 192,
            "use_amp": True,
        },
    )
    assert started.status_code == 202
    status = _wait_for_terminal_status(client, started.json()["job_id"])

    assert status["status"] == "failed"
    assert persistence_order == ["persist", "reload"]
    assert persisted_results[0]["model_id"] == "mobilenetv2"
    assert persisted_results[0]["accuracy"] == 0.9
    assert status["metrics"]["accuracy"] == 0.9
    assert "No module named 'torch'" in status["error"]
    assert "Start backend with .venv_training or install missing packages." in status["error"]


def test_training_api_reports_script_and_error_line_for_subprocess_failure(
    client,
    monkeypatch,
):
    _seed_ready_dataset(client)
    calls = _install_fake_pipeline(
        monkeypatch,
        client,
        failure_script="train_yolo.py",
        failure_output="[ERROR] No labels found in the classification dataset.",
    )

    started = client.post(
        "/api/training/start",
        json={"model_id": "yolov8"},
    )
    assert started.status_code == 202
    status = _wait_for_terminal_status(client, started.json()["job_id"])

    assert len(calls) == 3
    assert calls[2][1] == "-u"
    assert calls[2][2].endswith("training\\train_yolo.py")
    assert status["status"] == "failed"
    assert "train_yolo.py exited with code 1" in status["error"]
    assert "[ERROR] No labels found in the classification dataset." in status["error"]
    assert "-u" not in status["error"]


def test_training_api_enforces_concurrent_lock_and_cancel_endpoint(
    client,
    monkeypatch,
):
    _seed_ready_dataset(client)
    gate = threading.Event()
    process_started = threading.Event()
    _install_fake_pipeline(
        monkeypatch,
        client,
        gate=gate,
        started=process_started,
    )

    started = client.post(
        "/api/training/start",
        json={"model_id": "yolov8"},
    )
    assert started.status_code == 202
    job_id = started.json()["job_id"]
    assert process_started.wait(timeout=2)

    conflict = client.post(
        "/api/training/start",
        json={"model_id": "yolo26"},
    )
    assert conflict.status_code == 409

    cancelled = client.post(f"/api/training/cancel/{job_id}")
    assert cancelled.status_code == 200
    assert cancelled.json()["status"] in {"cancelling", "cancelled"}
    final = _wait_for_terminal_status(client, job_id)
    assert final["status"] == "cancelled"
