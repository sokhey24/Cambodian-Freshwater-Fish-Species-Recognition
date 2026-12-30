"""Validated, text-only row models for Google Sheets persistence."""

import base64
import json
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .api import PredictionItem


_IMAGE_FIELD_NAMES = {
    "image",
    "imagebytes",
    "imagedata",
    "imagebase64",
    "binary",
    "datauri",
}


def _contains_image_payload(value: object) -> bool:
    if isinstance(value, dict):
        for key, nested in value.items():
            normalized_key = re.sub(r"[^a-z0-9]", "", str(key).lower())
            if normalized_key in _IMAGE_FIELD_NAMES or _contains_image_payload(nested):
                return True
        return False
    if isinstance(value, list):
        return any(_contains_image_payload(item) for item in value)
    if not isinstance(value, str):
        return False

    text = value.strip()
    if text.lower().startswith("data:image/"):
        return True
    if len(text) < 64 or re.fullmatch(r"[A-Za-z0-9+/]+={0,2}", text) is None:
        return False
    try:
        decoded = base64.b64decode(text, validate=True)
    except ValueError:
        return False
    return (
        decoded.startswith(b"\x89PNG\r\n\x1a\n")
        or decoded.startswith(b"\xff\xd8\xff")
        or decoded.startswith((b"GIF87a", b"GIF89a"))
        or (decoded.startswith(b"RIFF") and decoded[8:12] == b"WEBP")
        or decoded.startswith(b"BM")
    )


class _SheetRow(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class PredictionHistoryRow(_SheetRow):
    record_id: str = Field(min_length=1, max_length=128)
    timestamp_utc: str = Field(min_length=1, max_length=64)
    image_filename: str = Field(min_length=1, max_length=255)
    model_id: Literal["mobilenetv2", "yolov8", "yolo26"]
    species_id: int = Field(ge=0, le=4)
    scientific_name: str = Field(min_length=1, max_length=255)
    confidence: float = Field(ge=0, le=1)
    top_k_json: str = Field(min_length=2, max_length=10000)
    status: Literal["success"]

    @field_validator("image_filename")
    @classmethod
    def filename_only(cls, value: str) -> str:
        if (
            value.startswith("data:")
            or "/" in value
            or "\\" in value
            or "\x00" in value
        ):
            raise ValueError("Only a filename may be stored; paths and image data are forbidden.")
        return value

    @field_validator("top_k_json")
    @classmethod
    def valid_top_k_json(cls, value: str) -> str:
        parsed = json.loads(value)
        if not isinstance(parsed, list) or not parsed or len(parsed) > 5:
            raise ValueError("top_k_json must contain one to five prediction objects.")
        if _contains_image_payload(parsed):
            raise ValueError("top_k_json must not contain image data.")
        for item in parsed:
            if not isinstance(item, dict):
                raise ValueError("top_k_json entries must be prediction objects.")
            PredictionItem.model_validate(item)
        return value


class SpeciesSheetRow(_SheetRow):
    class_id: int = Field(ge=0, le=4)
    class_name: str = Field(min_length=1, max_length=120)
    scientific_name: str = Field(min_length=1, max_length=255)
    khmer_name: str = Field(default="", max_length=255)
    khmer_name_status: str = Field(default="", max_length=80)
    taxonomy_json: str = Field(default="{}", max_length=10000)

    @field_validator("taxonomy_json")
    @classmethod
    def valid_taxonomy_json(cls, value: str) -> str:
        parsed = json.loads(value)
        if not isinstance(parsed, dict):
            raise ValueError("taxonomy_json must encode an object.")
        if _contains_image_payload(parsed):
            raise ValueError("taxonomy_json must not contain image data.")
        return value


class ModelResultSheetRow(_SheetRow):
    model_id: Literal["mobilenetv2", "yolov8", "yolo26"]
    accuracy: float = Field(ge=0, le=1)
    precision: float = Field(ge=0, le=1)
    recall: float = Field(ge=0, le=1)
    f1_score: float = Field(ge=0, le=1)
    inference_latency_ms_per_image: float = Field(ge=0)
    test_samples: int = Field(ge=1)
    split_manifest_sha256: str = Field(pattern=r"^[a-fA-F0-9]{64}$")
    evaluated_at_utc: str = Field(min_length=1, max_length=64)


class SystemLogRow(_SheetRow):
    timestamp_utc: str = Field(min_length=1, max_length=64)
    level: Literal["INFO", "WARNING", "ERROR"]
    event: str = Field(min_length=1, max_length=120)
    message: str = Field(min_length=1, max_length=1000)
    metadata_json: str = Field(default="{}", max_length=10000)

    @field_validator("message")
    @classmethod
    def no_image_message(cls, value: str) -> str:
        if _contains_image_payload(value):
            raise ValueError("System log messages must not contain image data.")
        return value

    @field_validator("metadata_json")
    @classmethod
    def valid_metadata_json(cls, value: str) -> str:
        parsed = json.loads(value)
        if not isinstance(parsed, dict):
            raise ValueError("metadata_json must encode an object.")
        if _contains_image_payload(parsed):
            raise ValueError("metadata_json must not contain image data.")
        return value
