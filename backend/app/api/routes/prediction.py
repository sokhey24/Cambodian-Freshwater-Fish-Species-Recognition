"""Image recognition routes."""

import json
import logging
from datetime import datetime, timezone
from uuid import uuid4

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool

from ...schemas.api import PredictionResponse
from ...services.google_sheets_service import GoogleSheetsServiceError
from ...utils.image_security import validate_and_save_upload

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api")


async def _predict(
    request: Request,
    image: UploadFile,
    model_id: str,
    top_k: int,
) -> tuple[dict, str]:
    registry = request.app.state.model_registry
    sheets = request.app.state.google_sheets
    saved_path = await validate_and_save_upload(image)
    predictor = registry.get(model_id)
    result = await run_in_threadpool(predictor.predict, str(saved_path), top_k)
    if result.get("error") == "model_not_trained":
        raise HTTPException(
            status_code=503,
            detail=result.get("message", "No valid trained checkpoint is available."),
        )
    if result.get("status") != "success" or not result.get("predictions"):
        raise HTTPException(status_code=503, detail="The model did not return valid predictions.")

    predictions = result["predictions"]
    fallback_names = {
        int(species["class_id"]): (species.get("khmer_name") or "").strip()
        for species in registry.species
    }
    sheet_names: dict[int, str] = {}
    if sheets.status == "ready":
        try:
            metadata_rows = await run_in_threadpool(sheets.get_species_metadata)
        except GoogleSheetsServiceError as exc:
            logger.warning("Could not read species metadata for prediction: %s", exc)
        else:
            for row in metadata_rows:
                try:
                    class_id = int(row["class_id"])
                except (KeyError, TypeError, ValueError):
                    logger.warning("Ignoring a Species row with an invalid class_id.")
                    continue
                khmer_name = (row.get("khmer_name") or "").strip()
                if khmer_name:
                    sheet_names[class_id] = khmer_name

    for prediction in predictions:
        class_id = prediction["class_id"]
        prediction["khmer_name"] = (
            sheet_names.get(class_id) or fallback_names.get(class_id) or None
        )

    top_prediction = predictions[0]
    timestamp = datetime.now(timezone.utc).isoformat()
    common_metadata = {
        "record_id": str(uuid4()),
        "timestamp_utc": timestamp,
        "image_filename": saved_path.name,
        "model_id": model_id,
        "species_id": top_prediction["class_id"],
        "scientific_name": top_prediction["scientific_name"],
        "confidence": top_prediction["confidence"],
        "top_k_json": json.dumps(predictions, ensure_ascii=True),
        "status": "success",
    }

    logging_errors: list[str] = []
    try:
        await run_in_threadpool(sheets.append_prediction_history, common_metadata)
    except (GoogleSheetsServiceError, ValueError) as exc:
        logging_errors.append("Prediction history could not be saved to Google Sheets.")
        logger.warning("Prediction history persistence failed: %s", exc)

    system_log = {
        "timestamp_utc": timestamp,
        "level": "INFO",
        "event": "prediction_completed",
        "message": f"Prediction completed with {model_id}.",
        "metadata_json": json.dumps(
            {
                "record_id": common_metadata["record_id"],
                "image_filename": saved_path.name,
                "model_id": model_id,
                "species_id": top_prediction["class_id"],
            }
        ),
    }
    try:
        await run_in_threadpool(sheets.append_system_log, system_log)
    except (GoogleSheetsServiceError, ValueError) as exc:
        logging_errors.append("Prediction event could not be saved to System_Logs.")
        logger.warning("System log persistence failed: %s", exc)

    sheets_logging = (
        "logged" if not logging_errors else "partial" if len(logging_errors) == 1 else "failed"
    )
    response = {
        "model_id": model_id,
        "image_filename": saved_path.name,
        "status": "success",
        "confidence": top_prediction["confidence"],
        "predictions": predictions,
        "sheets_logging": sheets_logging,
        "logging_errors": logging_errors,
    }
    legacy = {
        "model_id": model_id,
        "image": saved_path.name,
        "result": result,
    }
    return response, legacy


@router.post(
    "/recognition/predict",
    tags=["recognition"],
    response_model=PredictionResponse,
)
async def predict(
    request: Request,
    image: UploadFile = File(...),
    model_id: str = Form("mobilenetv2"),
    top_k: int = Form(default=5, ge=1, le=5),
) -> dict:
    """Run cached classifier inference; image bytes are never sent to Sheets."""
    modern_response, _ = await _predict(request, image, model_id, top_k)
    return modern_response


@router.post("/predict", tags=["prediction"])
async def legacy_predict(
    request: Request,
    image: UploadFile = File(...),
    model_id: str = Form("mobilenetv2"),
    top_k: int = Form(default=5, ge=1, le=5),
) -> dict:
    """Backward-compatible alias for the original prediction endpoint."""
    _, legacy_response = await _predict(request, image, model_id, top_k)
    return legacy_response
