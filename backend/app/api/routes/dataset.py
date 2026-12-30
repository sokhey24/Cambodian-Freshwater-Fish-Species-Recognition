"""Dataset statistics and secure multi-image upload endpoints."""

import json
import logging
import re

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool

from ...core.config import settings
from ...schemas.api import DatasetUploadResponse
from ...services.google_sheets_service import GoogleSheetsServiceError
from ...utils.image_security import validate_and_save_dataset_image

router = APIRouter(prefix="/api")
logger = logging.getLogger(__name__)
_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def _approved_classes(request: Request) -> list[dict]:
    registry = request.app.state.model_registry
    species = registry.species
    if (
        len(species) != 5
        or {item.get("class_id") for item in species} != set(range(5))
        or len({item.get("class_name") for item in species}) != 5
    ):
        raise HTTPException(
            status_code=503,
            detail="Approved fish class metadata is unavailable.",
        )
    return species


def _raw_counts(class_names: list[str]) -> dict[str, int]:
    raw_dir = settings.data_dir_path / "raw"
    counts = {class_name: 0 for class_name in class_names}
    for class_name in class_names:
        class_dir = raw_dir / class_name
        if class_dir.is_dir():
            counts[class_name] = sum(
                1
                for path in class_dir.iterdir()
                if path.is_file() and path.suffix.lower() in _IMAGE_EXTENSIONS
            )
    return counts


@router.get("/dataset/stats", tags=["dataset"])
async def dataset_stats(request: Request) -> dict:
    """Return live image counts for all approved classes."""
    classes = _approved_classes(request)
    class_names = [item["class_name"] for item in classes]
    per_class = _raw_counts(class_names)
    return {
        "source": "raw_dirs",
        "total_images": sum(per_class.values()),
        "per_class": per_class,
        "ready_for_training": all(count >= 10 for count in per_class.values()),
    }


@router.post(
    "/dataset/upload",
    tags=["dataset"],
    response_model=DatasetUploadResponse,
)
async def upload_dataset(
    request: Request,
    files: list[UploadFile] = File(...),
    class_name: str = Form(...),
    khmer_name: str | None = Form(default=None, max_length=120),
    habitat: str | None = Form(default=None, max_length=2000),
    description: str | None = Form(default=None, max_length=5000),
    source: str | None = Form(default=None, max_length=250),
    license: str | None = Form(default=None, max_length=250),
    location: str | None = Form(default=None, max_length=250),
    notes: str | None = Form(default=None, max_length=4000),
) -> DatasetUploadResponse:
    approved_classes = _approved_classes(request)
    class_info = next(
        (item for item in approved_classes if item["class_name"] == class_name),
        None,
    )
    if class_info is None:
        raise HTTPException(status_code=400, detail="class_name is not an approved fish class.")
    if not files:
        raise HTTPException(status_code=400, detail="At least one image file is required.")

    target_dir = settings.data_dir_path / "raw" / class_name
    rejected_files: list[dict[str, str]] = []
    saved_count = 0
    for upload_file in files:
        try:
            await validate_and_save_dataset_image(upload_file, target_dir)
            saved_count += 1
        except HTTPException as exc:
            filename = re.split(r"[\\/]", upload_file.filename or "unnamed")[-1]
            rejected_files.append(
                {
                    "filename": (filename or "unnamed")[:255],
                    "reason": str(exc.detail)[:500],
                }
            )

    per_class = _raw_counts([item["class_name"] for item in approved_classes])
    ready_for_training = all(count >= 10 for count in per_class.values())
    warnings: list[str] = []
    metadata_values = {
        "khmer_name": khmer_name,
        "habitat": habitat,
        "description": description,
        "source": source,
        "license": license,
        "location": location,
        "notes": notes,
    }
    metadata_provided = any(value is not None for value in metadata_values.values())
    metadata_saved = not metadata_provided
    if metadata_provided:
        provenance = {
            field: value.strip()
            for field, value in (
                ("source", source),
                ("license", license),
                ("location", location),
            )
            if value and value.strip()
        }
        taxonomy = class_info.get("taxonomy") or {}
        try:
            existing_rows = await run_in_threadpool(
                request.app.state.google_sheets.get_species_metadata
            )
            current = next(
                (
                    row
                    for row in existing_rows
                    if row.get("class_id") == str(class_info["class_id"])
                ),
                {},
            )
            metadata_notes = (
                notes.strip() if notes is not None else current.get("notes", "")
            )
            if provenance:
                provenance_text = "Dataset provenance: " + json.dumps(
                    provenance,
                    ensure_ascii=False,
                    sort_keys=True,
                )
                metadata_notes = "\n".join(
                    part for part in (metadata_notes, provenance_text) if part
                )
            species_data = {
                "class_id": class_info["class_id"],
                "class_name": class_info["class_name"],
                "scientific_name": class_info["scientific_name"],
                "khmer_name": (
                    current.get("khmer_name", "") if khmer_name is None else khmer_name
                ),
                "family": current.get("family") or taxonomy.get("family", ""),
                "habitat": current.get("habitat", "") if habitat is None else habitat,
                "description": (
                    current.get("description", "")
                    if description is None
                    else description
                ),
                "notes": metadata_notes,
            }
            await run_in_threadpool(
                request.app.state.google_sheets.upsert_species_info,
                species_data,
            )
            metadata_saved = True
        except (GoogleSheetsServiceError, ValueError) as exc:
            logger.warning("Dataset fish metadata could not be saved: %s", exc)
            warnings.append("Fish metadata could not be saved to Google Sheets.")

    system_log_saved = False
    log_detail = (
        f"Dataset upload class={class_name}; saved={saved_count}; "
        f"rejected={len(rejected_files)}; ready_for_training={ready_for_training}."
    )
    try:
        await run_in_threadpool(
            request.app.state.google_sheets.append_system_log,
            "INFO",
            "dataset_upload_batch",
            log_detail,
        )
        system_log_saved = True
    except (GoogleSheetsServiceError, ValueError) as exc:
        logger.warning("Dataset upload batch could not be logged: %s", exc)
        warnings.append("Dataset upload batch could not be logged to Google Sheets.")

    return DatasetUploadResponse(
        saved_count=saved_count,
        rejected_files=rejected_files,
        per_class=per_class,
        ready_for_training=ready_for_training,
        metadata_saved=metadata_saved,
        system_log_saved=system_log_saved,
        warnings=warnings,
    )
