"""FastAPI application factory and application-lifetime services."""

import logging
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from .core.config import settings
from .core.logging import setup_logging
from .ml.registry import ModelRegistry
from .services.google_sheets_service import GoogleSheetsService
from .services.training_service import TrainingService

setup_logging()
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncIterator[None]:
    """Initialize cached models and optional Sheets integration once at startup."""
    registry = ModelRegistry()
    await run_in_threadpool(registry.load_models)
    sheets = GoogleSheetsService()
    await run_in_threadpool(sheets.initialize)
    application.state.model_registry = registry
    application.state.google_sheets = sheets
    training = TrainingService(registry, sheets)
    application.state.training_service = training
    try:
        yield
    finally:
        await run_in_threadpool(training.shutdown)


app = FastAPI(
    title=settings.APP_NAME,
    description=(
        "REST API for Cambodian freshwater fish recognition. "
        "Predictions use trained PyTorch or Ultralytics checkpoints when available."
    ),
    version="0.1.0",
    debug=settings.DEBUG,
    openapi_url="/openapi.json",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(
    request: Request,
    exc: StarletteHTTPException,
) -> JSONResponse:
    detail = exc.detail if isinstance(exc.detail, str) else "The request could not be completed."
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": "http_error", "detail": detail},
        headers=exc.headers,
    )


@app.exception_handler(RequestValidationError)
async def request_validation_exception_handler(
    request: Request,
    exc: RequestValidationError,
) -> JSONResponse:
    return JSONResponse(
        status_code=422,
        content={
            "error": "validation_error",
            "detail": "Request data did not match the endpoint schema.",
            "fields": [
                {
                    "location": [str(part) for part in error["loc"]],
                    "message": error["msg"],
                    "type": error["type"],
                }
                for error in exc.errors()
            ],
        },
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled API error for %s %s", request.method, request.url.path)
    return JSONResponse(
        status_code=500,
        content={
            "error": "internal_server_error",
            "detail": "An unexpected server error occurred.",
        },
    )


from .api.routes import (  # noqa: E402
    config,
    dashboard,
    dataset,
    health,
    history,
    models,
    prediction,
    species,
    training,
)

app.include_router(health.router)
app.include_router(models.router)
app.include_router(prediction.router)
app.include_router(species.router)
app.include_router(dashboard.router)
app.include_router(dataset.router)
app.include_router(history.router)
app.include_router(config.router)
app.include_router(training.router)
