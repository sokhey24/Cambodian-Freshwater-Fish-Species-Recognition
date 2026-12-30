"""Model inventory and evaluation comparison endpoints."""

import json
import logging

from fastapi import APIRouter, Request
from fastapi.concurrency import run_in_threadpool

from ...core.config import settings
from ...schemas.api import ModelComparisonResponse, ModelResponse
from ...services.google_sheets_service import GoogleSheetsServiceError

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api")


@router.get("/models", tags=["models"], response_model=list[ModelResponse])
async def list_models(request: Request) -> list[dict]:
    return request.app.state.model_registry.list_models()


def _local_metrics() -> list[dict]:
    models = []
    for model_id in ("mobilenetv2", "yolov8", "yolo26"):
        path = settings.metrics_dir_path / f"{model_id}.json"
        if not path.is_file():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Skipping unreadable metrics file %s: %s", path.name, exc)
            continue
        models.append(
            {
                "model_id": model_id,
                "accuracy": data.get("accuracy"),
                "precision": data.get("precision"),
                "recall": data.get("recall"),
                "f1_score": data.get("f1_score"),
                "inference_latency_ms_per_image": data.get(
                    "inference_latency_ms_per_image"
                ),
                "test_samples": data.get("test_samples"),
                "split_manifest_sha256": data.get(
                    "test_split_sha256",
                    data.get("split_manifest_sha256"),
                ),
            }
        )
    return models


@router.get(
    "/models/comparison",
    tags=["models"],
    response_model=ModelComparisonResponse,
)
async def compare_models(request: Request) -> dict:
    sheets = request.app.state.google_sheets
    if sheets.status == "ready":
        try:
            rows = await run_in_threadpool(sheets.read_model_results)
            if rows:
                models = [
                    {
                        "model_id": row["model_id"],
                        "accuracy": float(row["accuracy"]),
                        "precision": float(row["precision"]),
                        "recall": float(row["recall"]),
                        "f1_score": float(row["f1_score"]),
                        "inference_latency_ms_per_image": float(
                            row["inference_latency_ms_per_image"]
                        ),
                        "test_samples": int(row["test_samples"]),
                        "split_manifest_sha256": row["split_manifest_sha256"],
                    }
                    for row in rows
                ]
                return {"source": "google_sheets", "models": models}
        except (GoogleSheetsServiceError, ValueError, KeyError) as exc:
            logger.warning("Could not read model comparison from Google Sheets: %s", exc)

    return {"source": "local_metrics", "models": _local_metrics()}
