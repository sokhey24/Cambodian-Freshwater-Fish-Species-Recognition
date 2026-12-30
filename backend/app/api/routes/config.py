"""Application configuration endpoint."""

from fastapi import APIRouter

from ...core.config import settings

router = APIRouter(prefix="/api")


@router.get("/config", tags=["config"])
async def config() -> dict:
    return {
        "app_name": settings.APP_NAME,
        "app_env": settings.APP_ENV,
        "debug": settings.DEBUG,
        "default_model": settings.DEFAULT_MODEL,
        "max_upload_mb": settings.MAX_UPLOAD_MB,
        "allowed_image_extensions": settings.allowed_extensions_list,
        "default_batch_size": settings.DEFAULT_BATCH_SIZE,
        "default_image_size": settings.DEFAULT_IMAGE_SIZE,
        "global_seed": settings.GLOBAL_SEED,
        "num_classes": 5,
    }
