"""Validated Google Sheets persistence with cached reads and serialized writes."""

import base64
import json
import logging
import re
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from ..core.config import settings
from ..schemas.sheets import (
    ModelResultSheetRow,
    PredictionHistoryRow,
    SystemLogRow,
)

logger = logging.getLogger(__name__)


class GoogleSheetsServiceError(RuntimeError):
    """A sanitized Sheets configuration or API error."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        retryable: bool = False,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retryable = retryable


class GoogleSheetsService:
    """Access four named worksheets without storing image bytes in spreadsheet cells."""

    SCOPES = ("https://www.googleapis.com/auth/spreadsheets",)
    HEADERS = {
        "Species": (
            "class_id",
            "class_name",
            "scientific_name",
            "khmer_name",
            "family",
            "habitat",
            "description",
            "notes",
            "updated_at",
        ),
        "Prediction_History": (
            "record_id",
            "timestamp_utc",
            "image_filename",
            "model_id",
            "species_id",
            "scientific_name",
            "confidence",
            "top_k_json",
            "status",
        ),
        "Model_Results": (
            "model_id",
            "accuracy",
            "precision",
            "recall",
            "f1_score",
            "inference_latency_ms_per_image",
            "test_samples",
            "split_manifest_sha256",
            "evaluated_at_utc",
        ),
        "System_Logs": (
            "timestamp_utc",
            "level",
            "event",
            "message",
            "metadata_json",
        ),
    }

    def __init__(self) -> None:
        self._service: Any = None
        self._spreadsheet_id = settings.GOOGLE_SHEETS_SPREADSHEET_ID
        self._status = "disabled"
        self._error: str | None = None
        self._cache: dict[str, tuple[float, list[dict[str, str]]]] = {}
        self._lock = threading.RLock()

    @property
    def status(self) -> str:
        return self._status

    @property
    def error(self) -> str | None:
        return self._error

    def initialize(self) -> bool:
        """Create a Sheets API client and ensure all worksheet headers exist."""
        file_credential = (settings.GOOGLE_SERVICE_ACCOUNT_FILE or "").strip() or None
        json_secret = settings.GOOGLE_SERVICE_ACCOUNT_JSON
        json_credential = (
            json_secret.get_secret_value().strip()
            if json_secret is not None
            else ""
        ) or None
        spreadsheet_id = (self._spreadsheet_id or "").strip() or None

        if not file_credential and json_credential is None and not spreadsheet_id:
            self._status = "disabled"
            self._error = None
            return False
        if not spreadsheet_id or (not file_credential and json_credential is None):
            self._status = "error"
            self._error = (
                "Configure a spreadsheet ID and exactly one service-account credential source."
            )
            logger.error("Google Sheets is misconfigured: %s", self._error)
            return False
        if file_credential and json_credential is not None:
            self._status = "error"
            self._error = "Configure either the service-account file or inline JSON, not both."
            logger.error("Google Sheets is misconfigured: %s", self._error)
            return False

        self._spreadsheet_id = spreadsheet_id

        try:
            from google.auth.exceptions import GoogleAuthError
            from google.oauth2.service_account import Credentials
            from googleapiclient.discovery import build
            from googleapiclient.errors import HttpError
        except ImportError:
            self._status = "error"
            self._error = "Google Sheets client dependencies are not installed."
            logger.error("%s", self._error)
            return False

        try:
            if json_credential is not None:
                try:
                    service_account_info = json.loads(json_credential)
                except json.JSONDecodeError as exc:
                    raise ValueError("GOOGLE_SERVICE_ACCOUNT_JSON is not valid JSON.") from exc
                if not isinstance(service_account_info, dict):
                    raise ValueError("GOOGLE_SERVICE_ACCOUNT_JSON must be a JSON object.")
                credentials = Credentials.from_service_account_info(
                    service_account_info,
                    scopes=self.SCOPES,
                )
            else:
                credential_path = settings.resolve(Path(file_credential))
                if not credential_path.is_file():
                    raise ValueError("GOOGLE_SERVICE_ACCOUNT_FILE does not identify a file.")
                credentials = Credentials.from_service_account_file(
                    str(credential_path),
                    scopes=self.SCOPES,
                )

            self._service = build(
                "sheets",
                "v4",
                credentials=credentials,
                cache_discovery=False,
            )
            self._ensure_worksheets(HttpError)
            self._status = "ready"
            self._error = None
            logger.info("Google Sheets integration initialized.")
            return True
        except (
            GoogleAuthError,
            HttpError,
            OSError,
            ValueError,
            GoogleSheetsServiceError,
        ) as exc:
            self._service = None
            self._status = "error"
            self._error = self._safe_error_message(exc)
            logger.error("Google Sheets initialization failed: %s", self._error)
            return False

    @staticmethod
    def _safe_error_message(exc: Exception) -> str:
        if isinstance(exc, GoogleSheetsServiceError):
            return str(exc)
        if exc.__class__.__name__ == "HttpError":
            status = getattr(getattr(exc, "resp", None), "status", None)
            suffix = " Check API quota and spreadsheet sharing permissions." if status == 403 else ""
            return f"Google Sheets API request failed (HTTP {status}).{suffix}"
        if isinstance(exc, ImportError):
            return "Google Sheets client dependencies are not installed."
        if isinstance(exc, OSError):
            return "Could not read the configured service-account credential file."
        if isinstance(exc, ValueError):
            return str(exc)
        return "Google Sheets authentication or initialization failed."

    def _ensure_worksheets(self, http_error_type: type[Exception]) -> None:
        response = self._execute(
            self._service.spreadsheets().get(
                spreadsheetId=self._spreadsheet_id,
                fields="sheets.properties.title",
            ),
            "read spreadsheet metadata",
            http_error_type,
        )
        existing = {
            sheet["properties"]["title"]
            for sheet in response.get("sheets", [])
            if "properties" in sheet and "title" in sheet["properties"]
        }
        missing = [title for title in self.HEADERS if title not in existing]
        if missing:
            self._execute(
                self._service.spreadsheets().batchUpdate(
                    spreadsheetId=self._spreadsheet_id,
                    body={
                        "requests": [
                            {"addSheet": {"properties": {"title": title}}}
                            for title in missing
                        ]
                    },
                ),
                "create worksheets",
                http_error_type,
            )

        for title, headers in self.HEADERS.items():
            response = self._execute(
                self._service.spreadsheets()
                .values()
                .get(
                    spreadsheetId=self._spreadsheet_id,
                    range=f"'{title}'!1:1",
                ),
                f"read {title} headers",
                http_error_type,
            )
            rows = response.get("values", [])
            if not rows:
                self._execute(
                    self._service.spreadsheets()
                    .values()
                    .update(
                        spreadsheetId=self._spreadsheet_id,
                        range=f"'{title}'!A1",
                        valueInputOption="RAW",
                        body={"values": [list(headers)]},
                    ),
                    f"initialize {title} headers",
                    http_error_type,
                )
            elif tuple(rows[0]) != headers:
                raise GoogleSheetsServiceError(
                    f"Worksheet {title} has an unexpected header row."
                )

    def _require_ready(self) -> Any:
        if self._status != "ready" or self._service is None:
            detail = self._error or "Google Sheets is not configured."
            raise GoogleSheetsServiceError(detail)
        return self._service

    @staticmethod
    def _execute(request: Any, operation: str, http_error_type: type[Exception]) -> dict:
        try:
            return request.execute()
        except http_error_type as exc:
            status_code = getattr(getattr(exc, "resp", None), "status", None)
            retryable = status_code == 429 or (
                isinstance(status_code, int) and status_code >= 500
            )
            message = f"Google Sheets could not {operation} (HTTP {status_code})."
            if status_code == 403:
                message += " Check API quota and spreadsheet sharing permissions."
            raise GoogleSheetsServiceError(
                message,
                status_code=status_code,
                retryable=retryable,
            ) from exc

    def _append_row(self, worksheet: str, payload: BaseModel) -> None:
        values = payload.model_dump(mode="json")
        row = [values.get(header, "") for header in self.HEADERS[worksheet]]
        self._write_values(worksheet, row)

    def _write_values(self, worksheet: str, row: list[Any]) -> None:
        service = self._require_ready()
        from googleapiclient.errors import HttpError

        with self._lock:
            self._execute(
                service.spreadsheets()
                .values()
                .append(
                    spreadsheetId=self._spreadsheet_id,
                    range=f"'{worksheet}'!A1",
                    valueInputOption="RAW",
                    insertDataOption="INSERT_ROWS",
                    body={"values": [row]},
                ),
                f"append to {worksheet}",
                HttpError,
            )
            self._cache.pop(worksheet, None)

    def _read_rows(self, worksheet: str) -> list[dict[str, str]]:
        service = self._require_ready()
        now = time.monotonic()
        with self._lock:
            cached = self._cache.get(worksheet)
            if (
                settings.GOOGLE_SHEETS_CACHE_SECONDS > 0
                and cached is not None
                and now - cached[0] < settings.GOOGLE_SHEETS_CACHE_SECONDS
            ):
                return [dict(row) for row in cached[1]]

            from googleapiclient.errors import HttpError

            response = self._execute(
                service.spreadsheets()
                .values()
                .get(
                    spreadsheetId=self._spreadsheet_id,
                    range=f"'{worksheet}'!A:Z",
                ),
                f"read {worksheet}",
                HttpError,
            )
            values = response.get("values", [])
            expected_headers = self.HEADERS[worksheet]
            if not values:
                records: list[dict[str, str]] = []
            elif tuple(values[0]) != expected_headers:
                raise GoogleSheetsServiceError(
                    f"Worksheet {worksheet} has an unexpected header row."
                )
            else:
                records = [
                    {
                        header: str(row[index]) if index < len(row) else ""
                        for index, header in enumerate(expected_headers)
                    }
                    for row in values[1:]
                    if any(cell != "" for cell in row)
                ]

            self._cache[worksheet] = (time.monotonic(), records)
            return [dict(row) for row in records]

    @staticmethod
    def _validate_row(schema: type[BaseModel], payload: dict[str, Any]) -> BaseModel:
        try:
            return schema.model_validate(payload)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"Invalid Google Sheets row payload for {schema.__name__}.") from exc

    def append_prediction_history(self, payload: dict[str, Any]) -> None:
        row = self._validate_row(PredictionHistoryRow, payload)
        self._append_row("Prediction_History", row)

    def append_prediction(self, record: dict[str, Any]) -> None:
        """Append one validated prediction record."""
        self.append_prediction_history(record)

    def append_species(self, payload: dict[str, Any]) -> None:
        """Compatibility wrapper; species rows are now inserted or updated."""
        species_data = dict(payload)
        taxonomy_json = species_data.pop("taxonomy_json", None)
        species_data.pop("khmer_name_status", None)
        if taxonomy_json is not None:
            taxonomy = json.loads(taxonomy_json)
            species_data.setdefault("family", taxonomy.get("family", ""))
        self.upsert_species_info(species_data)

    def get_species_list(self) -> list[dict[str, str]]:
        """Return cached species metadata from the Species worksheet."""
        return self._read_rows("Species")

    def get_species_metadata(self) -> list[dict[str, str]]:
        """Return cached fish metadata from the Species worksheet."""
        return self._read_rows("Species")

    def upsert_species_info(self, species_data: dict[str, Any]) -> dict[str, str]:
        """Insert or replace a species metadata row by its approved class ID."""
        row = self._validate_species_info(species_data)
        values = [row[header] for header in self.HEADERS["Species"]]

        with self._lock:
            existing_rows = self._read_rows("Species")
            row_number = next(
                (
                    index
                    for index, existing in enumerate(existing_rows, start=2)
                    if existing.get("class_id") == row["class_id"]
                ),
                None,
            )
            service = self._require_ready()
            from googleapiclient.errors import HttpError

            if row_number is None:
                self._execute(
                    service.spreadsheets()
                    .values()
                    .append(
                        spreadsheetId=self._spreadsheet_id,
                        range="'Species'!A1",
                        valueInputOption="RAW",
                        insertDataOption="INSERT_ROWS",
                        body={"values": [values]},
                    ),
                    "upsert species information",
                    HttpError,
                )
            else:
                self._execute(
                    service.spreadsheets()
                    .values()
                    .update(
                        spreadsheetId=self._spreadsheet_id,
                        range=f"'Species'!A{row_number}:I{row_number}",
                        valueInputOption="RAW",
                        body={"values": [values]},
                    ),
                    "upsert species information",
                    HttpError,
                )
            self._cache.pop("Species", None)
        return row

    @staticmethod
    def _approved_species() -> dict[int, dict[str, str]]:
        try:
            data = json.loads(settings.CLASS_MAP_PATH.read_text(encoding="utf-8"))
            classes = data["classes"]
            approved = {
                item["class_id"]: {
                    "class_name": item["class_name"],
                    "scientific_name": item["scientific_name"],
                }
                for item in classes
            }
        except (OSError, json.JSONDecodeError, KeyError, TypeError) as exc:
            raise ValueError("Approved fish class metadata could not be loaded.") from exc

        if (
            len(approved) != 5
            or set(approved) != set(range(5))
            or len({item["class_name"] for item in approved.values()}) != 5
        ):
            raise ValueError("class_map.json must contain exactly five approved fish classes.")
        return approved

    @classmethod
    def _validate_species_info(cls, payload: dict[str, Any]) -> dict[str, str]:
        if not isinstance(payload, dict):
            raise ValueError("Species information must be an object.")
        allowed = {
            "class_id",
            "class_name",
            "scientific_name",
            "khmer_name",
            "family",
            "habitat",
            "description",
            "notes",
            "updated_at",
        }
        unknown = set(payload) - allowed
        if unknown:
            raise ValueError(f"Unknown species metadata fields: {', '.join(sorted(unknown))}.")

        class_id = payload.get("class_id")
        if type(class_id) is not int or class_id not in range(5):
            raise ValueError("class_id must be an integer from 0 through 4.")
        approved = cls._approved_species()
        class_info = approved[class_id]
        if payload.get("class_name") != class_info["class_name"]:
            raise ValueError("class_name must match one of the five approved class-map entries.")
        if payload.get("scientific_name") != class_info["scientific_name"]:
            raise ValueError("scientific_name must match the approved class-map entry.")

        limits = {
            "khmer_name": 255,
            "family": 255,
            "habitat": 1000,
            "description": 5000,
            "notes": 5000,
        }
        result = {
            "class_id": str(class_id),
            "class_name": class_info["class_name"],
            "scientific_name": class_info["scientific_name"],
        }
        for field, max_length in limits.items():
            value = payload.get(field, "")
            if value is None:
                value = ""
            if not isinstance(value, str) or len(value) > max_length:
                raise ValueError(f"{field} must be text with at most {max_length} characters.")
            if GoogleSheetsService._contains_image_data(value):
                raise ValueError(f"{field} must not contain binary image data.")
            result[field] = value.strip()

        updated_at = payload.get("updated_at")
        if updated_at is None:
            updated_at = datetime.now(timezone.utc).isoformat()
        elif isinstance(updated_at, datetime):
            updated_at = updated_at.astimezone(timezone.utc).isoformat()
        elif isinstance(updated_at, str):
            updated_at = updated_at.strip()
            if not updated_at or len(updated_at) > 64:
                raise ValueError("updated_at must be a non-empty timestamp of at most 64 characters.")
        else:
            raise ValueError("updated_at must be a timestamp string or datetime.")
        result["updated_at"] = updated_at
        return result

    @staticmethod
    def _contains_image_data(value: str) -> bool:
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

    def append_model_result(self, payload: dict[str, Any]) -> None:
        row = self._validate_row(ModelResultSheetRow, payload)
        self._append_row("Model_Results", row)

    def append_system_log(
        self,
        level: str | dict[str, Any],
        event: str | None = None,
        detail: str | None = None,
    ) -> None:
        if isinstance(level, dict):
            payload = level
        else:
            if event is None or detail is None:
                raise ValueError("event and detail are required when appending a system log.")
            payload = {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "level": level.upper(),
                "event": event,
                "message": detail,
                "metadata_json": "{}",
            }
        row = self._validate_row(SystemLogRow, payload)
        self._append_row("System_Logs", row)

    def read_prediction_history(self) -> list[dict[str, str]]:
        return self._read_rows("Prediction_History")

    def read_species(self) -> list[dict[str, str]]:
        return self.get_species_list()

    def read_model_results(self) -> list[dict[str, str]]:
        return self._read_rows("Model_Results")

    def read_system_logs(self) -> list[dict[str, str]]:
        return self._read_rows("System_Logs")
