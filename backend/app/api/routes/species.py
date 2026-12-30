"""Approved species catalogue endpoints."""

import logging
import mimetypes
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse

from ...core.config import settings
from ...schemas.api import SpeciesResponse, SpeciesUpdateRequest
from ...services.google_sheets_service import GoogleSheetsServiceError
from ...utils.image_security import validate_and_save_dataset_image

router = APIRouter(prefix="/api")
logger = logging.getLogger(__name__)

_METADATA_FIELDS = (
    "khmer_name",
    "family",
    "habitat",
    "description",
    "notes",
    "updated_at",
)


def _species_image_dir(species_id: int) -> Path:
    return settings.storage_dir_path / "species_images" / str(species_id)


def _find_species_image(species_id: int) -> Path | None:
    image_dir = _species_image_dir(species_id)
    if not image_dir.is_dir():
        return None
    images = [
        path
        for path in image_dir.iterdir()
        if path.is_file() and path.suffix.lower() in settings.allowed_extensions_list
    ]
    return max(images, key=lambda path: path.stat().st_mtime_ns) if images else None


def _merge_species_metadata(
    species: dict,
    metadata: dict[str, str] | None = None,
) -> dict:
    merged = dict(species)
    metadata = metadata or {}
    taxonomy = merged.get("taxonomy") or {}
    for field in _METADATA_FIELDS:
        value = metadata.get(field)
        if value:
            merged[field] = value
        elif field == "family" and taxonomy.get("family"):
            merged[field] = taxonomy["family"]
        else:
            merged.setdefault(field, None)
    if metadata.get("khmer_name"):
        merged["khmer_name_status"] = "available"
    merged["image_url"] = (
        f"/api/species/{merged['class_id']}/image"
        if _find_species_image(merged["class_id"])
        else None
    )
    return merged


async def _species_with_metadata(request: Request) -> list[dict]:
    species_list = request.app.state.model_registry.species
    try:
        metadata_rows = await run_in_threadpool(
            request.app.state.google_sheets.get_species_metadata
        )
    except GoogleSheetsServiceError as exc:
        logger.warning("Could not read species metadata from Google Sheets: %s", exc)
        metadata_rows = []

    metadata_by_id: dict[int, dict[str, str]] = {}
    for row in metadata_rows:
        try:
            metadata_by_id[int(row["class_id"])] = row
        except (KeyError, ValueError):
            logger.warning("Ignoring a Species row with an invalid class_id.")
    return [
        _merge_species_metadata(species, metadata_by_id.get(species["class_id"]))
        for species in species_list
    ]


@router.get("/species", tags=["species"], response_model=list[SpeciesResponse])
async def list_species(request: Request) -> list[dict]:
    return await _species_with_metadata(request)


@router.get(
    "/species/{species_id}",
    tags=["species"],
    response_model=SpeciesResponse,
)
async def get_species(species_id: int, request: Request) -> dict:
    for species in await _species_with_metadata(request):
        if species["class_id"] == species_id:
            return species
    raise HTTPException(status_code=404, detail=f"Unknown species ID: {species_id}")


@router.post("/species/{species_id}/image", tags=["species"])
async def upload_species_image(
    species_id: int,
    request: Request,
    image: UploadFile = File(...),
) -> dict:
    registry = request.app.state.model_registry
    approved = next(
        (species for species in registry.species if species["class_id"] == species_id),
        None,
    )
    if approved is None:
        raise HTTPException(status_code=404, detail=f"Unknown species ID: {species_id}")

    image_dir = _species_image_dir(species_id)
    saved_path = await validate_and_save_dataset_image(image, image_dir)
    for existing_path in image_dir.iterdir():
        if (
            existing_path != saved_path
            and existing_path.is_file()
            and existing_path.suffix.lower() in settings.allowed_extensions_list
        ):
            existing_path.unlink()
    return {
        "class_id": species_id,
        "image_url": f"/api/species/{species_id}/image",
    }


@router.get("/species/{species_id}/image", tags=["species"])
async def get_species_image(species_id: int, request: Request) -> FileResponse:
    if not any(
        species["class_id"] == species_id
        for species in request.app.state.model_registry.species
    ):
        raise HTTPException(status_code=404, detail=f"Unknown species ID: {species_id}")
    image_path = _find_species_image(species_id)
    if image_path is None:
        raise HTTPException(status_code=404, detail="No image is available for this species.")
    return FileResponse(
        image_path,
        media_type=mimetypes.guess_type(image_path.name)[0] or "application/octet-stream",
        headers={"Cache-Control": "no-store"},
    )


@router.put(
    "/species/{species_id}",
    tags=["species"],
    response_model=SpeciesResponse,
)
async def update_species(
    species_id: int,
    payload: SpeciesUpdateRequest,
    request: Request,
) -> dict:
    approved = next(
        (
            species
            for species in request.app.state.model_registry.species
            if species["class_id"] == species_id
        ),
        None,
    )
    if approved is None:
        raise HTTPException(status_code=404, detail=f"Unknown species ID: {species_id}")

    sheets = request.app.state.google_sheets
    try:
        rows = await run_in_threadpool(sheets.get_species_metadata)
    except GoogleSheetsServiceError as exc:
        raise HTTPException(
            status_code=503,
            detail="Species metadata storage is unavailable.",
        ) from exc

    current = next(
        (row for row in rows if row.get("class_id") == str(species_id)),
        {},
    )
    taxonomy = approved.get("taxonomy") or {}
    species_data: dict[str, str | int] = {
        "class_id": species_id,
        "class_name": approved["class_name"],
        "scientific_name": approved["scientific_name"],
        "khmer_name": current.get("khmer_name", ""),
        "family": current.get("family") or taxonomy.get("family", ""),
        "habitat": current.get("habitat", ""),
        "description": current.get("description", ""),
        "notes": current.get("notes", ""),
    }
    species_data.update(payload.model_dump(exclude_unset=True))
    try:
        saved = await run_in_threadpool(sheets.upsert_species_info, species_data)
        await run_in_threadpool(
            sheets.append_system_log,
            "INFO",
            "species_metadata_updated",
            f"Updated metadata for approved species class_id={species_id}.",
        )
    except GoogleSheetsServiceError as exc:
        logger.warning("Could not save species metadata: %s", exc)
        raise HTTPException(
            status_code=503,
            detail="Species metadata could not be saved to Google Sheets.",
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail="Species metadata did not pass validation.",
        ) from exc
    return _merge_species_metadata(approved, saved)
