"""Tests for fixed-command background training orchestration."""

import io
import json
import logging
import os
import sys
import threading
from pathlib import Path

import pytest

from backend.app.core.config import settings
from backend.app.schemas.training import TrainingStartRequest
from backend.app.services import training_service
from backend.app.services.google_sheets_service import GoogleSheetsServiceError
from backend.app.services.training_service import TrainingService


class _Registry:
    def __init__(self):
        self.reloaded = []

    def reload_model(self, model_id):
        self.reloaded.append(model_id)
        return True


class _Sheets:
    def __init__(self):
        self.results = []
        self.logs = []

    def append_model_result(self, payload):
        self.results.append(payload)

    def append_system_log(self, *args):
        self.logs.append(args)


def _prepare_dataset(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(settings, "DATA_DIR", "dataset")
    monkeypatch.setattr(settings, "RESULTS_DIR", "results")
    names = [
        "anabas_testudineus",
        "barbonymus_gonionotus",
        "channa_micropeltes",
        "channa_striata",
        "pangasianodon_hypophthalmus",
    ]
    for class_name in names:
        class_dir = tmp_path / "dataset" / "raw" / class_name
        class_dir.mkdir(parents=True)
        for index in range(10):
            (class_dir / f"{index}.jpg").write_bytes(b"placeholder")


def test_training_pipeline_runs_fixed_commands_and_persists_metrics(
    monkeypatch,
    tmp_path,
):
    _prepare_dataset(monkeypatch, tmp_path)
    registry = _Registry()
    sheets = _Sheets()
    calls = []

    class _Process:
        def __init__(self):
            self.stdout = io.StringIO(
                "[INFO] starting\n[EPOCH 1/2] train_loss=0.1\n"
            )
            self.returncode = 0

        def wait(self):
            return self.returncode

        def poll(self):
            return self.returncode

        def terminate(self):
            self.returncode = -15

    def fake_popen(command, **kwargs):
        calls.append((command, kwargs))
        if command[2].endswith("evaluate.py"):
            metrics_dir = settings.metrics_dir_path
            metrics_dir.mkdir(parents=True)
            (metrics_dir / "mobilenetv2.json").write_text(
                json.dumps(
                    {
                        "model_id": "mobilenetv2",
                        "accuracy": 0.9,
                        "precision": 0.8,
                        "recall": 0.7,
                        "f1_score": 0.75,
                        "inference_latency_ms_per_image": 12.5,
                        "test_samples": 20,
                        "test_split_sha256": "a" * 64,
                    }
                ),
                encoding="utf-8",
            )
        return _Process()

    monkeypatch.setattr(training_service.subprocess, "Popen", fake_popen)
    service = TrainingService(registry, sheets)
    accepted = service.start(
        TrainingStartRequest(
            model_id="mobilenetv2",
            epochs=2,
            batch_size=8,
            img_size=192,
            use_amp=True,
        )
    )
    service._threads[accepted.job_id].join(timeout=5)

    status = service.get(accepted.job_id)
    assert status.status == "succeeded"
    assert status.progress_percent == 100
    assert status.metrics["accuracy"] == 0.9
    assert registry.reloaded == ["mobilenetv2"]
    assert sheets.results[0]["split_manifest_sha256"] == "a" * 64
    assert sheets.logs[0][1] == "training_completed"
    assert len(calls) == 4
    assert all(isinstance(command, list) for command, _ in calls)
    assert all(kwargs["shell"] is False for _, kwargs in calls)
    assert all(command[0] == sys.executable for command, _ in calls)
    assert [command[2].rsplit("\\", 1)[-1] for command, _ in calls] == [
        "validate_and_dedup.py",
        "split_dataset.py",
        "train_mobilenetv2.py",
        "evaluate.py",
    ]
    assert "--amp" in calls[2][0]
    assert calls[2][0][calls[2][0].index("--workers") + 1] == "2"


def test_reload_failure_keeps_evaluation_results_and_explains_recovery(
    monkeypatch,
    tmp_path,
):
    _prepare_dataset(monkeypatch, tmp_path)
    sheets = _Sheets()

    class _FailingRegistry:
        def reload_model(self, model_id):
            assert model_id == "mobilenetv2"
            assert sheets.results
            raise RuntimeError("Missing package 'torch' in current Python environment.")

    class _Process:
        def __init__(self):
            self.stdout = io.StringIO("")
            self.returncode = 0

        def wait(self):
            return self.returncode

        def poll(self):
            return self.returncode

        def terminate(self):
            self.returncode = -15

    def fake_popen(command, **_kwargs):
        if command[2].endswith("evaluate.py"):
            metrics_dir = settings.metrics_dir_path
            metrics_dir.mkdir(parents=True)
            (metrics_dir / "mobilenetv2.json").write_text(
                json.dumps(
                    {
                        "model_id": "mobilenetv2",
                        "accuracy": 0.9,
                        "precision": 0.8,
                        "recall": 0.7,
                        "f1_score": 0.75,
                        "inference_latency_ms_per_image": 12.5,
                        "test_samples": 20,
                        "test_split_sha256": "a" * 64,
                    }
                ),
                encoding="utf-8",
            )
        return _Process()

    monkeypatch.setattr(training_service.subprocess, "Popen", fake_popen)
    service = TrainingService(_FailingRegistry(), sheets)
    accepted = service.start(
        TrainingStartRequest(
            model_id="mobilenetv2",
            epochs=2,
            batch_size=8,
            img_size=192,
            use_amp=True,
        )
    )
    service._threads[accepted.job_id].join(timeout=5)

    status = service.get(accepted.job_id)
    assert status.status == "failed"
    assert status.metrics["accuracy"] == 0.9
    assert sheets.results[0]["accuracy"] == 0.9
    assert status.error == (
        "Checkpoint saved, but backend failed to reload model: Missing package "
        "'torch' in current Python environment. Start backend with "
        ".venv_training or install missing packages."
    )
    log_path = settings.resolve(Path("logs") / f"training_{accepted.job_id}.log")
    assert status.error in log_path.read_text(encoding="utf-8")


def test_sheets_persistence_warnings_include_root_causes(caplog):
    class _FailingSheets:
        def append_model_result(self, _payload):
            raise GoogleSheetsServiceError("Model_Results quota exceeded.")

        def append_system_log(self, *_args):
            raise GoogleSheetsServiceError("System_Logs access denied.")

    service = TrainingService(_Registry(), _FailingSheets())
    metrics = {
        "model_id": "mobilenetv2",
        "accuracy": 0.9,
        "precision": 0.8,
        "recall": 0.7,
        "f1_score": 0.75,
        "inference_latency_ms_per_image": 12.5,
        "test_samples": 20,
    }

    with caplog.at_level(logging.WARNING, logger=training_service.__name__):
        service._persist_results("job-1", metrics, io.StringIO())
        service._persist_failure_log("job-1", "reload failed")

    assert "Model_Results quota exceeded." in caplog.text
    assert "System_Logs access denied." in caplog.text


def test_unchanged_dataset_skips_validation_and_split(monkeypatch, tmp_path):
    _prepare_dataset(monkeypatch, tmp_path)
    service = TrainingService(_Registry(), _Sheets())
    metadata_dir = settings.data_dir_path / "metadata"
    split_dir = settings.data_dir_path / "splits"
    metadata_dir.mkdir(parents=True)
    split_dir.mkdir(parents=True)
    (metadata_dir / "manifest.json").write_text("{}", encoding="utf-8")
    (split_dir / "split_manifest.json").write_text("{}", encoding="utf-8")
    fingerprint = service._raw_dataset_fingerprint()
    service._store_raw_dataset_fingerprint(fingerprint)
    calls = []

    class _Process:
        def __init__(self):
            self.stdout = io.StringIO("")
            self.returncode = 0

        def wait(self):
            return self.returncode

        def poll(self):
            return self.returncode

        def terminate(self):
            self.returncode = -15

    def fake_popen(command, **kwargs):
        calls.append(command)
        if command[2].endswith("evaluate.py"):
            metrics_dir = settings.metrics_dir_path
            metrics_dir.mkdir(parents=True)
            (metrics_dir / "mobilenetv2.json").write_text(
                json.dumps(
                    {
                        "model_id": "mobilenetv2",
                        "accuracy": 0.9,
                        "precision": 0.8,
                        "recall": 0.7,
                        "f1_score": 0.75,
                        "inference_latency_ms_per_image": 12.5,
                        "test_samples": 20,
                    }
                ),
                encoding="utf-8",
            )
        return _Process()

    monkeypatch.setattr(training_service.subprocess, "Popen", fake_popen)
    accepted = service.start(TrainingStartRequest(model_id="mobilenetv2"))
    service._threads[accepted.job_id].join(timeout=5)

    assert service.get(accepted.job_id).status == "succeeded"
    assert [Path(command[2]).name for command in calls] == [
        "train_mobilenetv2.py",
        "evaluate.py",
    ]
    log_path = settings.resolve(f"logs/training_{accepted.job_id}.log")
    assert "[INFO] Dataset unchanged — reusing existing manifest and split." in (
        log_path.read_text(encoding="utf-8")
    )


def test_raw_fingerprint_detects_added_removed_and_modified_files(monkeypatch, tmp_path):
    _prepare_dataset(monkeypatch, tmp_path)
    service = TrainingService(_Registry(), _Sheets())
    metadata_dir = settings.data_dir_path / "metadata"
    split_dir = settings.data_dir_path / "splits"
    metadata_dir.mkdir(parents=True)
    split_dir.mkdir(parents=True)
    (metadata_dir / "manifest.json").write_text("{}", encoding="utf-8")
    (split_dir / "split_manifest.json").write_text("{}", encoding="utf-8")
    options = TrainingStartRequest(model_id="mobilenetv2").model_dump()
    image = settings.data_dir_path / "raw" / "anabas_testudineus" / "0.jpg"

    service._store_raw_dataset_fingerprint(service._raw_dataset_fingerprint())
    assert service._can_reuse_dataset_preparation(options)

    image.write_bytes(b"modified image bytes")
    assert not service._can_reuse_dataset_preparation(options)

    service._store_raw_dataset_fingerprint(service._raw_dataset_fingerprint())
    stat = image.stat()
    os.utime(image, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
    assert not service._can_reuse_dataset_preparation(options)

    service._store_raw_dataset_fingerprint(service._raw_dataset_fingerprint())
    added = image.parent / "added.jpg"
    added.write_bytes(b"new image")
    assert not service._can_reuse_dataset_preparation(options)

    service._store_raw_dataset_fingerprint(service._raw_dataset_fingerprint())
    added.unlink()
    assert not service._can_reuse_dataset_preparation(options)


def test_training_cancel_terminates_running_subprocess(monkeypatch, tmp_path):
    _prepare_dataset(monkeypatch, tmp_path)
    terminated = threading.Event()
    spawned = threading.Event()

    class _BlockingOutput:
        def __iter__(self):
            terminated.wait(timeout=5)
            return iter(())

    class _Process:
        def __init__(self):
            self.stdout = _BlockingOutput()
            self.returncode = None
            spawned.set()

        def wait(self):
            terminated.wait(timeout=5)
            return self.returncode

        def poll(self):
            return self.returncode

        def terminate(self):
            self.returncode = -15
            terminated.set()

    monkeypatch.setattr(training_service.subprocess, "Popen", lambda *args, **kwargs: _Process())
    service = TrainingService(_Registry(), _Sheets())
    accepted = service.start(TrainingStartRequest(model_id="yolov8"))
    assert spawned.wait(timeout=2)
    cancelled = service.cancel(accepted.job_id)
    service._threads[accepted.job_id].join(timeout=5)

    assert cancelled.status in {"running", "cancelling", "cancelled"}
    assert service.get(accepted.job_id).status == "cancelled"
    assert terminated.is_set()


def test_cancel_is_rejected_after_job_enters_finalization(monkeypatch, tmp_path):
    _prepare_dataset(monkeypatch, tmp_path)
    reload_started = threading.Event()
    allow_reload = threading.Event()

    class _BlockingRegistry(_Registry):
        def reload_model(self, model_id):
            reload_started.set()
            allow_reload.wait(timeout=5)
            return super().reload_model(model_id)

    class _Process:
        def __init__(self):
            self.stdout = io.StringIO("")
            self.returncode = 0

        def wait(self):
            return self.returncode

        def poll(self):
            return self.returncode

        def terminate(self):
            self.returncode = -15

    def fake_popen(command, **kwargs):
        if command[2].endswith("evaluate.py"):
            metrics_dir = settings.metrics_dir_path
            metrics_dir.mkdir(parents=True)
            (metrics_dir / "yolo26.json").write_text(
                json.dumps(
                    {
                        "model_id": "yolo26",
                        "accuracy": 0.9,
                        "precision": 0.9,
                        "recall": 0.9,
                        "f1_score": 0.9,
                        "inference_latency_ms_per_image": 5.0,
                        "test_samples": 10,
                        "test_split_sha256": "b" * 64,
                    }
                ),
                encoding="utf-8",
            )
        return _Process()

    monkeypatch.setattr(training_service.subprocess, "Popen", fake_popen)
    service = TrainingService(_BlockingRegistry(), _Sheets())
    accepted = service.start(TrainingStartRequest(model_id="yolo26"))
    assert reload_started.wait(timeout=3)

    from fastapi import HTTPException

    with pytest.raises(HTTPException) as exc:
        service.cancel(accepted.job_id)
    assert exc.value.status_code == 409

    allow_reload.set()
    service._threads[accepted.job_id].join(timeout=5)
    assert service.get(accepted.job_id).status == "succeeded"


def test_log_setup_failure_marks_job_failed_and_releases_lock(monkeypatch, tmp_path):
    _prepare_dataset(monkeypatch, tmp_path)
    (tmp_path / "logs").write_text("not a directory", encoding="utf-8")
    service = TrainingService(_Registry(), _Sheets())
    accepted = service.start(TrainingStartRequest(model_id="mobilenetv2"))
    service._threads[accepted.job_id].join(timeout=5)

    assert service.get(accepted.job_id).status == "failed"
    assert service.get(accepted.job_id).error
    assert service._active_job_id is None


def test_tif_is_not_counted_when_validator_does_not_accept_it(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(settings, "DATA_DIR", "dataset")
    names = [
        "anabas_testudineus",
        "barbonymus_gonionotus",
        "channa_micropeltes",
        "channa_striata",
        "pangasianodon_hypophthalmus",
    ]
    for class_name in names:
        class_dir = tmp_path / "dataset" / "raw" / class_name
        class_dir.mkdir(parents=True)
        for index in range(9):
            (class_dir / f"{index}.jpg").write_bytes(b"placeholder")
        (class_dir / "ignored.tif").write_bytes(b"placeholder")

    counts = TrainingService(_Registry(), _Sheets())._dataset_counts()

    assert set(counts.values()) == {9}


def test_log_tail_exposes_only_last_100_lines(tmp_path):
    log_path = tmp_path / "training.log"
    log_path.write_text(
        "".join(f"line {index}\n" for index in range(150)),
        encoding="utf-8",
    )

    assert TrainingService._tail(log_path, 100) == [
        f"line {index}" for index in range(50, 150)
    ]


def test_start_rejects_second_active_job(monkeypatch, tmp_path):
    _prepare_dataset(monkeypatch, tmp_path)
    service = TrainingService(_Registry(), _Sheets())
    service._active_job_id = "already-active"
    service._jobs["already-active"] = {
        "status": "running",
        "started_at": 1,
    }

    from fastapi import HTTPException

    with pytest.raises(HTTPException) as exc:
        service.start(TrainingStartRequest(model_id="yolo26"))

    assert exc.value.status_code == 409


@pytest.mark.parametrize("model_id", ["yolov8", "yolo26"])
def test_yolo_commands_select_requested_model_and_evaluate(model_id, tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "PROJECT_ROOT", tmp_path)
    service = TrainingService(_Registry(), _Sheets())
    commands = service._commands(
        TrainingStartRequest(model_id=model_id, use_amp=False, quick_test=True).model_dump()
    )

    assert commands[2][2].endswith("train_yolo.py")
    assert commands[2][commands[2].index("--model") + 1] == model_id
    assert "--amp" not in commands[2]
    assert "--fast" in commands[2]
    assert commands[3][-4:] == ["--model", model_id, "--device", "auto"]
