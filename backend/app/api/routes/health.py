"""Health-check routes."""

import importlib
import importlib.util
import re
import sys

from fastapi import APIRouter, Request

from ...core.config import settings
from ...schemas.api import HealthResponse

router = APIRouter(prefix="/api")

_RUNTIME_PACKAGES = ("torch", "torchvision", "ultralytics", "googleapiclient")


def _package_available(module_name: str) -> bool:
    try:
        return importlib.util.find_spec(module_name) is not None
    except (ImportError, ValueError):
        return False


def _cuda_available(torch_available: bool) -> bool:
    if not torch_available:
        return False
    try:
        torch = importlib.import_module("torch")
        return bool(torch.cuda.is_available())
    except (ImportError, OSError, RuntimeError):
        return False


def _safe_sheets_error(error: str | None) -> str | None:
    if not error:
        return None

    safe_messages = {
        "GOOGLE_SERVICE_ACCOUNT_JSON is not valid JSON.",
        "GOOGLE_SERVICE_ACCOUNT_JSON must be a JSON object.",
        "Configure either GOOGLE_SERVICE_ACCOUNT_FILE or GOOGLE_SERVICE_ACCOUNT_JSON.",
        "Configure a Google Sheets spreadsheet ID to enable Sheets integration.",
        "Could not read the configured service-account credential file.",
        "Google Sheets client dependencies are not installed.",
        "Google Sheets authentication or initialization failed.",
    }
    if error in safe_messages:
        return error

    match = re.match(r"^Google Sheets .*?HTTP (\d{3})", error)
    if match:
        return f"Google Sheets request failed (HTTP {match.group(1)})."
    return "Google Sheets initialization failed."


@router.get("/health", tags=["health"], response_model=HealthResponse)
async def health(request: Request) -> dict:
    registry = request.app.state.model_registry
    sheets = request.app.state.google_sheets
    dependencies = {
        package: _package_available(package)
        for package in _RUNTIME_PACKAGES
    }
    safe_sheets_error = _safe_sheets_error(sheets.error)
    if sheets.status == "ready":
        sheets_diagnostic = "connected"
    elif sheets.status == "disabled":
        sheets_diagnostic = "disabled"
    else:
        sheets_diagnostic = (
            f"error: {safe_sheets_error}"
            if safe_sheets_error
            else "error: Google Sheets initialization failed."
        )

    return {
        "status": "ok",
        "app": settings.APP_NAME,
        "environment": settings.APP_ENV,
        "models_loaded": registry.models_loaded,
        "google_sheets": sheets.status,
        "google_sheets_error": safe_sheets_error,
        "runtime_diagnostics": {
            "python_executable": sys.executable,
            "dependencies": {
                **dependencies,
                "cuda_available": _cuda_available(dependencies["torch"]),
            },
            "missing_dependencies": [
                package for package, available in dependencies.items() if not available
            ],
            "google_sheets_status": sheets_diagnostic,
        },
    }


@router.get("/", tags=["health"])
async def root() -> dict:
    return {
        "name": settings.APP_NAME,
        "version": "0.1.0",
        "health": "/api/health",
        "models": "/api/models",
    }
