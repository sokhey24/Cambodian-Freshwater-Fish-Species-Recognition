"""Aggregated prediction statistics."""

import logging

from fastapi import APIRouter, Request
from fastapi.concurrency import run_in_threadpool

from ...schemas.api import DashboardStatistics
from ...services.excel_db import ExcelDB
from ...services.google_sheets_service import GoogleSheetsServiceError

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api")


def _statistics(records: list[dict], source: str) -> dict:
    by_model: dict[str, int] = {}
    by_species: dict[str, int] = {}
    for record in records:
        model_id = str(record.get("model_id") or "unknown")
        species = str(
            record.get("scientific_name")
            or record.get("species")
            or "unknown"
        )
        by_model[model_id] = by_model.get(model_id, 0) + 1
        by_species[species] = by_species.get(species, 0) + 1
    return {
        "source": source,
        "total_predictions": len(records),
        "predictions_by_model": by_model,
        "predictions_by_species": by_species,
    }


@router.get(
    "/dashboard/statistics",
    tags=["dashboard"],
    response_model=DashboardStatistics,
)
async def dashboard_statistics(request: Request) -> dict:
    sheets = request.app.state.google_sheets
    if sheets.status == "ready":
        try:
            records = await run_in_threadpool(sheets.read_prediction_history)
            return _statistics(records, "google_sheets")
        except GoogleSheetsServiceError as exc:
            logger.warning("Could not read dashboard history from Google Sheets: %s", exc)

    records = await run_in_threadpool(ExcelDB().read_history)
    return _statistics(records, "excel_fallback")
