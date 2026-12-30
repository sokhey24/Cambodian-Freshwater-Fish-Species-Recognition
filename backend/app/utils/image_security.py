"""Image upload security utilities."""

import threading
import warnings
import uuid
from pathlib import Path

from fastapi import HTTPException, UploadFile
from PIL import Image

from ..core.config import settings

_PIL_IMAGE_LOCK = threading.Lock()


def _allowed_extensions() -> set[str]:
    return {e.strip().lower() for e in settings.allowed_extensions_list}


async def validate_and_save_upload(upload: UploadFile) -> Path:
    """Validate and save a prediction image in the configured upload directory."""
    return await _validate_and_save_image(upload, settings.uploads_dir_path)


async def validate_and_save_dataset_image(
    upload_file: UploadFile,
    target_dir: str | Path,
) -> Path:
    """Validate and save a dataset image beneath the caller's approved class folder."""
    return await _validate_and_save_image(upload_file, Path(target_dir))


def _image_errors() -> tuple[type[BaseException], ...]:
    return (
        Image.DecompressionBombError,
        Image.DecompressionBombWarning,
        Image.UnidentifiedImageError,
        OSError,
        SyntaxError,
        ValueError,
    )


async def _validate_and_save_image(upload: UploadFile, target_dir: Path) -> Path:
    """Run all upload checks once for prediction and dataset image storage."""
    # Enforce upload size limit.
    upload.file.seek(0, 2)
    size_bytes = upload.file.tell()
    upload.file.seek(0)
    max_bytes = settings.MAX_UPLOAD_MB * 1024 * 1024
    if size_bytes > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"File too large. Maximum allowed size is {settings.MAX_UPLOAD_MB} MB.",
        )

    filename = upload.filename or ""
    ext = Path(filename).suffix.lower()
    if ext not in _allowed_extensions():
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file extension '{ext}'. Allowed: {sorted(_allowed_extensions())}.",
        )

    data = await upload.read()
    try:
        from io import BytesIO

        with _PIL_IMAGE_LOCK:
            previous_pixel_limit = Image.MAX_IMAGE_PIXELS
            Image.MAX_IMAGE_PIXELS = settings.PILLOW_MAX_IMAGE_PIXELS
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("error", Image.DecompressionBombWarning)
                    with Image.open(BytesIO(data)) as img:
                        img.verify()
                with warnings.catch_warnings():
                    warnings.simplefilter("error", Image.DecompressionBombWarning)
                    with Image.open(BytesIO(data)) as img:
                        width, height = img.size
            finally:
                Image.MAX_IMAGE_PIXELS = previous_pixel_limit
    except _image_errors():
        raise HTTPException(status_code=400, detail="Uploaded file is not a valid image.")

    if width > settings.MAX_IMAGE_DIMENSION_PIXELS or height > settings.MAX_IMAGE_DIMENSION_PIXELS:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Image dimensions {width}x{height} exceed maximum "
                f"{settings.MAX_IMAGE_DIMENSION_PIXELS}px."
            ),
        )

    target_dir = target_dir.resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    dest = target_dir / f"{uuid.uuid4().hex}{ext}"
    with dest.open("xb") as output:
        output.write(data)
    return dest
