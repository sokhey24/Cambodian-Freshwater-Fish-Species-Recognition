"""Single-job background training orchestration."""

import hashlib
import json
import logging
import os
import re
import subprocess
import sys
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import HTTPException

from ..core.config import settings
from ..schemas.training import TrainingJobStatus, TrainingStartRequest
from .google_sheets_service import GoogleSheetsServiceError

logger = logging.getLogger(__name__)
_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}
_EPOCH_PATTERN = re.compile(r"(?:\[EPOCH\s+|Epoch\s+)(\d+)\s*/\s*(\d+)", re.IGNORECASE)
_RAW_FINGERPRINT_ALGORITHM = "relative-path-size-mtime-v1"


class TrainingService:
    """Run one fixed training pipeline at a time without blocking API requests."""

    def __init__(self, registry: Any, sheets: Any) -> None:
        self._registry = registry
        self._sheets = sheets
        self._lock = threading.RLock()
        self._jobs: dict[str, dict[str, Any]] = {}
        self._cancel_events: dict[str, threading.Event] = {}
        self._processes: dict[str, subprocess.Popen[str]] = {}
        self._threads: dict[str, threading.Thread] = {}
        self._finalizing_jobs: set[str] = set()
        self._active_job_id: str | None = None

    def start(self, request: TrainingStartRequest) -> TrainingJobStatus:
        with self._lock:
            if self._active_job_id is not None:
                active = self._jobs.get(self._active_job_id)
                if active and active["status"] in {"queued", "running", "cancelling"}:
                    raise HTTPException(
                        status_code=409,
                        detail="A training job is already running.",
                    )

            counts = self._dataset_counts()
            insufficient = {
                name: count
                for name, count in counts.items()
                if count < request.min_images_per_class
            }
            if insufficient:
                details = ", ".join(
                    f"{name}: {count}/{request.min_images_per_class}"
                    for name, count in counts.items()
                )
                raise HTTPException(
                    status_code=400,
                    detail=f"Dataset is not ready; image counts (required per class): {details}.",
                )

            job_id = uuid.uuid4().hex
            now = datetime.now(timezone.utc)
            job = {
                "job_id": job_id,
                "model_id": request.model_id,
                "status": "queued",
                "current_step": "Queued",
                "progress_percent": 0,
                "metrics": None,
                "error": None,
                "started_at": now,
                "finished_at": None,
            }
            self._jobs[job_id] = job
            cancel_event = threading.Event()
            self._cancel_events[job_id] = cancel_event
            self._active_job_id = job_id
            thread = threading.Thread(
                target=self._run_job,
                args=(job_id, request.model_dump(), cancel_event),
                name=f"training-{job_id}",
                daemon=True,
            )
            self._threads[job_id] = thread
            thread.start()
            return self._snapshot(job_id)

    def get(self, job_id: str) -> TrainingJobStatus:
        with self._lock:
            if job_id not in self._jobs:
                raise HTTPException(status_code=404, detail="Training job was not found.")
        return self._snapshot(job_id)

    def list_jobs(self) -> list[TrainingJobStatus]:
        with self._lock:
            job_ids = sorted(
                self._jobs,
                key=lambda item: self._jobs[item]["started_at"],
                reverse=True,
            )
        return [self._snapshot(job_id) for job_id in job_ids]

    def cancel(self, job_id: str) -> TrainingJobStatus:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise HTTPException(status_code=404, detail="Training job was not found.")
            if (
                job_id in self._finalizing_jobs
                or job["status"] not in {"queued", "running", "cancelling"}
            ):
                raise HTTPException(status_code=409, detail="Training job is not active.")
            job["status"] = "cancelling"
            job["current_step"] = "Cancellation requested"
            cancel_event = self._cancel_events[job_id]
            process = self._processes.get(job_id)
            cancel_event.set()

        if process is not None and process.poll() is None:
            try:
                process.terminate()
            except OSError:
                logger.warning("Could not terminate training subprocess for job %s.", job_id)
        return self._snapshot(job_id)

    def shutdown(self) -> None:
        with self._lock:
            job_id = self._active_job_id
        if job_id is None:
            return
        try:
            self.cancel(job_id)
        except HTTPException:
            return
        thread = self._threads.get(job_id)
        if thread is not None:
            thread.join(timeout=10)

    def _dataset_counts(self) -> dict[str, int]:
        try:
            class_map = json.loads(settings.CLASS_MAP_PATH.read_text(encoding="utf-8"))
            classes = class_map["classes"]
            if (
                len(classes) != 5
                or {item["class_id"] for item in classes} != set(range(5))
                or len({item["class_name"] for item in classes}) != 5
            ):
                raise ValueError("class_map.json must contain exactly five approved classes.")
        except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            raise HTTPException(
                status_code=503,
                detail="Approved fish class metadata could not be loaded.",
            ) from exc

        raw_dir = settings.data_dir_path / "raw"
        counts = {}
        for item in classes:
            class_name = item["class_name"]
            class_dir = raw_dir / class_name
            counts[class_name] = (
                sum(
                    1
                    for path in class_dir.iterdir()
                    if path.is_file() and path.suffix.lower() in _IMAGE_EXTENSIONS
                )
                if class_dir.is_dir()
                else 0
            )
        return counts

    def _snapshot(self, job_id: str) -> TrainingJobStatus:
        with self._lock:
            job = dict(self._jobs[job_id])
        log_path = settings.resolve(Path("logs") / f"training_{job_id}.log")
        try:
            logs_tail = self._tail(log_path, 100)
        except FileNotFoundError:
            logs_tail = []
        return TrainingJobStatus(**job, logs_tail=logs_tail)

    def _run_job(
        self,
        job_id: str,
        options: dict[str, Any],
        cancel_event: threading.Event,
    ) -> None:
        log_path = settings.resolve(Path("logs") / f"training_{job_id}.log")
        try:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with log_path.open("a", encoding="utf-8", buffering=1) as log_file:
                self._write_log(log_file, f"[INFO] Training job {job_id} started.")
                commands = self._commands(options)
                if self._can_reuse_dataset_preparation(options):
                    self._write_log(
                        log_file,
                        "[INFO] Dataset unchanged — reusing existing manifest and split.",
                    )
                elif not self._prepare_dataset(
                    job_id,
                    options,
                    commands[:2],
                    log_file,
                    cancel_event,
                ):
                    self._finish(job_id, "cancelled", "Cancelled")
                    return

                for index, command in enumerate(commands[2:], start=2):
                    if cancel_event.is_set():
                        self._finish(job_id, "cancelled", "Cancelled")
                        return
                    label = (
                        f"Training {options['model_id']}"
                        if index == 2
                        else "Evaluating model"
                    )
                    self._set_running(job_id, label, (index * 20) + 5)
                    self._run_command(job_id, command, index, options, log_file, cancel_event)
                    if cancel_event.is_set():
                        self._finish(job_id, "cancelled", "Cancelled")
                        return

                with self._lock:
                    if cancel_event.is_set():
                        self._finish(job_id, "cancelled", "Cancelled")
                        return
                    self._finalizing_jobs.add(job_id)

                metrics_path = settings.metrics_dir_path / f"{options['model_id']}.json"
                if not metrics_path.is_file():
                    raise RuntimeError(f"Evaluation metrics were not produced: {metrics_path.name}.")
                metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
                if not isinstance(metrics, dict) or metrics.get("model_id") != options["model_id"]:
                    raise ValueError("Evaluation metrics do not match the requested model.")

                self._persist_results(job_id, metrics, log_file)
                self._set_running(job_id, "Reloading trained model", 95)
                try:
                    self._registry.reload_model(options["model_id"])
                except Exception as exc:
                    reload_reason = str(exc).strip() or type(exc).__name__
                    punctuation = "" if reload_reason.endswith((".", "!", "?")) else "."
                    error = (
                        f"Checkpoint saved, but backend failed to reload model: "
                        f"{reload_reason}{punctuation} "
                        "Start backend with .venv_training or install missing packages."
                    )
                    self._write_log(log_file, f"[ERROR] {error}")
                    logger.warning("Training job %s could not reload model: %s", job_id, exc)
                    self._persist_failure_log(job_id, error)
                    self._finish(
                        job_id,
                        "failed",
                        "Training and evaluation completed; model reload failed",
                        metrics=metrics,
                        error=error,
                    )
                    return
                self._finish(job_id, "succeeded", "Training and evaluation complete", metrics)
                self._write_log(log_file, "[DONE] Training and evaluation completed.")
        except Exception as exc:
            logger.exception("Training job %s failed.", job_id)
            try:
                with log_path.open("a", encoding="utf-8", buffering=1) as log_file:
                    self._write_log(log_file, f"[ERROR] {exc}")
                    self._persist_failure_log(job_id, str(exc))
            except OSError:
                logger.exception("Could not append failure details for training job %s.", job_id)
            status = "cancelled" if cancel_event.is_set() else "failed"
            self._finish(job_id, status, "Cancelled" if status == "cancelled" else "Failed", error=str(exc))
        finally:
            with self._lock:
                self._processes.pop(job_id, None)
                self._finalizing_jobs.discard(job_id)
                if self._active_job_id == job_id:
                    self._active_job_id = None

    def _raw_dataset_fingerprint(self) -> dict[str, Any]:
        raw_dir = settings.data_dir_path / "raw"
        records = []
        if raw_dir.is_dir():
            for path in sorted(raw_dir.rglob("*")):
                if path.is_file():
                    stat = path.stat()
                    records.append(
                        [
                            path.relative_to(raw_dir).as_posix(),
                            stat.st_size,
                            stat.st_mtime_ns,
                        ]
                    )
        fingerprint_bytes = json.dumps(
            records,
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        return {
            "algorithm": _RAW_FINGERPRINT_ALGORITHM,
            "sha256": hashlib.sha256(fingerprint_bytes).hexdigest(),
            "file_count": len(records),
        }

    def _can_reuse_dataset_preparation(self, options: dict[str, Any]) -> bool:
        if not options.get("skip_prepare_if_unchanged", True):
            return False

        metadata_manifest = settings.data_dir_path / "metadata" / "manifest.json"
        split_manifest = settings.data_dir_path / "splits" / "split_manifest.json"
        fingerprint_path = split_manifest.parent / ".raw_fingerprint.json"
        if not metadata_manifest.is_file() or not split_manifest.is_file():
            return False

        try:
            saved_fingerprint = json.loads(fingerprint_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False

        current_fingerprint = self._raw_dataset_fingerprint()
        return (
            isinstance(saved_fingerprint, dict)
            and saved_fingerprint.get("algorithm") == _RAW_FINGERPRINT_ALGORITHM
            and saved_fingerprint.get("sha256") == current_fingerprint["sha256"]
        )

    def _store_raw_dataset_fingerprint(
        self,
        fingerprint: dict[str, Any],
    ) -> None:
        fingerprint_path = (
            settings.data_dir_path / "splits" / ".raw_fingerprint.json"
        )
        fingerprint_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = fingerprint_path.with_name(
            f"{fingerprint_path.name}.{uuid.uuid4().hex}.tmp"
        )
        temporary_path.write_text(
            json.dumps(fingerprint, indent=2) + "\n",
            encoding="utf-8",
        )
        temporary_path.replace(fingerprint_path)

    def _prepare_dataset(
        self,
        job_id: str,
        options: dict[str, Any],
        commands: list[list[str]],
        log_file: Any,
        cancel_event: threading.Event,
    ) -> bool:
        baseline = self._raw_dataset_fingerprint()
        for attempt in range(3):
            for index, command in enumerate(commands):
                if cancel_event.is_set():
                    return False
                label = (
                    "Validating and deduplicating"
                    if index == 0
                    else "Creating stratified splits"
                )
                self._set_running(job_id, label, (index * 20) + 5)
                self._run_command(
                    job_id,
                    command,
                    index,
                    options,
                    log_file,
                    cancel_event,
                )
                if cancel_event.is_set():
                    return False

            prepared_fingerprint = self._raw_dataset_fingerprint()
            if prepared_fingerprint["sha256"] == baseline["sha256"]:
                self._store_raw_dataset_fingerprint(prepared_fingerprint)
                return True
            if attempt < 2:
                self._write_log(
                    log_file,
                    "[WARNING] Dataset changed while preparing; rerunning validation and split.",
                )
            baseline = prepared_fingerprint

        raise RuntimeError(
            "Dataset kept changing during preparation; validation and split could not stabilize."
        )

    def _commands(self, options: dict[str, Any]) -> list[list[str]]:
        project_root = settings.PROJECT_ROOT
        training_python = project_root / ".venv_training" / "Scripts" / "python.exe"
        executable = str(training_python if training_python.is_file() else Path(sys.executable))
        base = [
            executable,
            "-u",
            str(project_root / "training" / "validate_and_dedup.py"),
        ]
        commands = [
            base,
            [executable, "-u", str(project_root / "training" / "split_dataset.py")],
        ]
        training_script = (
            "train_mobilenetv2.py"
            if options["model_id"] == "mobilenetv2"
            else "train_yolo.py"
        )
        train_command = [
            executable,
            "-u",
            str(project_root / "training" / training_script),
        ]
        if training_script == "train_yolo.py":
            train_command.extend(["--model", options["model_id"]])
        train_command.extend(
            [
                "--epochs",
                str(options["epochs"]),
                "--batch-size",
                str(options["batch_size"]),
                "--img-size",
                str(options["img_size"]),
                "--seed",
                str(options["seed"]),
            ]
        )
        if options["use_amp"]:
            train_command.append("--amp")
        if training_script == "train_mobilenetv2.py":
            train_command.extend(["--workers", str(options.get("workers", 2))])
        elif options.get("quick_test", False):
            train_command.append("--fast")
        commands.append(train_command)
        commands.append(
            [
                executable,
                "-u",
                str(project_root / "training" / "evaluate.py"),
                "--model",
                options["model_id"],
                "--device",
                "auto",
            ]
        )
        return commands

    def _run_command(
        self,
        job_id: str,
        command: list[str],
        index: int,
        options: dict[str, Any],
        log_file: Any,
        cancel_event: threading.Event,
    ) -> None:
        self._write_log(log_file, f"[COMMAND] {' '.join(command)}")
        process = subprocess.Popen(
            command,
            cwd=str(settings.PROJECT_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            shell=False,
        )
        with self._lock:
            self._processes[job_id] = process
            if cancel_event.is_set() and process.poll() is None:
                process.terminate()

        last_error_line = None
        if process.stdout is not None:
            for line in process.stdout:
                text = line.rstrip()
                if text:
                    self._write_log(log_file, text)
                    self._update_progress_from_line(job_id, index, options, text)
                    if "[ERROR]" in text:
                        last_error_line = self._sanitize_process_error(text)
        return_code = process.wait()
        with self._lock:
            self._processes.pop(job_id, None)
        if cancel_event.is_set():
            return
        if return_code != 0:
            script_name = next(
                (
                    Path(argument).name
                    for argument in command
                    if Path(argument).suffix.lower() == ".py"
                ),
                "training script",
            )
            message = f"{script_name} exited with code {return_code}"
            if last_error_line:
                message = f"{message}: {last_error_line}"
            else:
                message = f"{message}."
            raise RuntimeError(message)

    @staticmethod
    def _sanitize_process_error(line: str) -> str:
        normalized = re.sub(r"[\x00-\x1f\x7f]+", " ", line)
        return " ".join(normalized.split())[:500]

    def _update_progress_from_line(
        self,
        job_id: str,
        index: int,
        options: dict[str, Any],
        line: str,
    ) -> None:
        if index != 2:
            return
        match = _EPOCH_PATTERN.search(line)
        if not match:
            return
        epoch, total = int(match.group(1)), int(match.group(2))
        if total > 0:
            percent = 25 + int(55 * min(epoch, total) / total)
            self._set_running(
                job_id,
                f"Training {options['model_id']} (epoch {epoch}/{total})",
                percent,
            )

    def _set_running(self, job_id: str, step: str, percent: int) -> None:
        with self._lock:
            job = self._jobs[job_id]
            if job["status"] != "cancelling":
                job["status"] = "running"
                job["current_step"] = step
                job["progress_percent"] = max(job["progress_percent"], min(percent, 99))

    def _finish(
        self,
        job_id: str,
        status: str,
        step: str,
        metrics: dict[str, Any] | None = None,
        error: str | None = None,
    ) -> None:
        with self._lock:
            job = self._jobs[job_id]
            job["status"] = status
            job["current_step"] = step
            job["finished_at"] = datetime.now(timezone.utc)
            job["error"] = error
            if metrics is not None:
                job["metrics"] = metrics
            if status == "succeeded":
                job["progress_percent"] = 100

    def _persist_results(self, job_id: str, metrics: dict[str, Any], log_file: Any) -> None:
        timestamp = datetime.now(timezone.utc).isoformat()
        result_row = {
            "model_id": metrics["model_id"],
            "accuracy": metrics["accuracy"],
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "f1_score": metrics["f1_score"],
            "inference_latency_ms_per_image": metrics["inference_latency_ms_per_image"],
            "test_samples": metrics["test_samples"],
            "split_manifest_sha256": metrics.get(
                "split_manifest_sha256",
                metrics.get("test_split_sha256"),
            ),
            "evaluated_at_utc": timestamp,
        }
        try:
            self._sheets.append_model_result(result_row)
        except (GoogleSheetsServiceError, ValueError, KeyError) as exc:
            self._write_log(log_file, f"[WARNING] Model_Results persistence failed: {exc}")
            logger.warning("Could not persist Model_Results for training job %s: %s", job_id, exc)

        try:
            self._sheets.append_system_log(
                "INFO",
                "training_completed",
                f"Training job {job_id} completed for model {metrics['model_id']}.",
            )
        except (GoogleSheetsServiceError, ValueError) as exc:
            self._write_log(log_file, f"[WARNING] System_Logs persistence failed: {exc}")
            logger.warning("Could not persist training completion log for job %s: %s", job_id, exc)

    def _persist_failure_log(self, job_id: str, detail: str) -> None:
        try:
            self._sheets.append_system_log(
                "ERROR",
                "training_failed",
                f"Training job {job_id} failed: {detail[:700]}",
            )
        except (GoogleSheetsServiceError, ValueError) as exc:
            logger.warning("Could not persist failure log for training job %s: %s", job_id, exc)

    @staticmethod
    def _write_log(log_file: Any, message: str) -> None:
        log_file.write(message + os.linesep)
        log_file.flush()

    @staticmethod
    def _tail(path: Path, line_count: int) -> list[str]:
        chunk_size = 8192
        with path.open("rb") as log_file:
            log_file.seek(0, os.SEEK_END)
            position = log_file.tell()
            chunks: list[bytes] = []
            newline_count = 0
            while position > 0 and newline_count <= line_count:
                size = min(chunk_size, position)
                position -= size
                log_file.seek(position)
                chunk = log_file.read(size)
                chunks.append(chunk)
                newline_count += chunk.count(b"\n")
        content = b"".join(reversed(chunks)).decode("utf-8", errors="replace")
        return content.splitlines()[-line_count:]
