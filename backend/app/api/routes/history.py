"""Prediction history endpoint (reads from Excel DB)."""

from fastapi import APIRouter

from ...services.excel_db import ExcelDB

router = APIRouter(prefix="/api")


@router.get("/history", tags=["history"])
async def history() -> list:
    db = ExcelDB()
    return db.read_history()
