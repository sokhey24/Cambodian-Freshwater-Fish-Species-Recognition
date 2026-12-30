import base64
import json
import sys
import threading
import time
import types
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
from pydantic import SecretStr, ValidationError

from backend.app.core.config import settings
from backend.app.schemas.sheets import PredictionHistoryRow, SystemLogRow
from backend.app.services.google_sheets_service import (
    GoogleSheetsService,
    GoogleSheetsServiceError,
)


def _install_google_error_stub(monkeypatch):
    package = types.ModuleType("googleapiclient")
    package.__path__ = []
    errors = types.ModuleType("googleapiclient.errors")

    class HttpError(Exception):
        pass

    errors.HttpError = HttpError
    package.errors = errors
    monkeypatch.setitem(sys.modules, "googleapiclient", package)
    monkeypatch.setitem(sys.modules, "googleapiclient.errors", errors)


def _log_payload(message="test event"):
    return {
        "timestamp_utc": "2025-01-01T00:00:00+00:00",
        "level": "INFO",
        "event": "test_event",
        "message": message,
        "metadata_json": "{}",
    }


class _Request:
    def __init__(self, execute):
        self._execute = execute

    def execute(self):
        return self._execute()


class _FakeValues:
    def __init__(self):
        self.rows = []
        self.read_calls = 0
        self.active_writes = 0
        self.max_active_writes = 0
        self._counter_lock = threading.Lock()

    def get(self, spreadsheetId, range):
        self.read_calls += 1
        headers = list(GoogleSheetsService.HEADERS["System_Logs"])
        return _Request(lambda: {"values": [headers, *self.rows]})

    def append(self, spreadsheetId, range, valueInputOption, insertDataOption, body):
        row = body["values"][0]

        def execute():
            with self._counter_lock:
                self.active_writes += 1
                self.max_active_writes = max(
                    self.max_active_writes,
                    self.active_writes,
                )
            time.sleep(0.01)
            self.rows.append(row)
            with self._counter_lock:
                self.active_writes -= 1
            return {}

        return _Request(execute)


class _FakeSpeciesValues:
    def __init__(self):
        self.rows = []
        self.read_calls = 0
        self.append_calls = 0
        self.update_calls = 0

    def get(self, spreadsheetId, range):
        self.read_calls += 1
        headers = list(GoogleSheetsService.HEADERS["Species"])
        return _Request(lambda: {"values": [headers, *self.rows]})

    def append(self, spreadsheetId, range, valueInputOption, insertDataOption, body):
        def execute():
            self.append_calls += 1
            self.rows.append(body["values"][0])
            return {}

        return _Request(execute)

    def update(self, spreadsheetId, range, valueInputOption, body):
        row_number = int(range.split("A")[1].split(":")[0])

        def execute():
            self.update_calls += 1
            self.rows[row_number - 2] = body["values"][0]
            return {}

        return _Request(execute)


class _FakeSpreadsheets:
    def __init__(self, values):
        self._values = values

    def values(self):
        return self._values


class _FakeService:
    def __init__(self, values):
        self._spreadsheets = _FakeSpreadsheets(values)

    def spreadsheets(self):
        return self._spreadsheets


class _InitializationValues:
    def __init__(self):
        self.rows = {}

    def get(self, spreadsheetId, range):
        title = range.split("'")[1]
        return _Request(lambda: {"values": self.rows.get(title, [])})

    def update(self, spreadsheetId, range, valueInputOption, body):
        title = range.split("'")[1] if "'" in range else next(
            name for name, headers in GoogleSheetsService.HEADERS.items()
            if list(headers) == body["values"][0]
        )
        return _Request(lambda: self.rows.__setitem__(title, body["values"]))


class _InitializationSpreadsheets:
    def __init__(self):
        self.values_api = _InitializationValues()
        self.titles = []

    def get(self, spreadsheetId, fields):
        return _Request(
            lambda: {
                "sheets": [
                    {"properties": {"title": title}}
                    for title in self.titles
                ]
            }
        )

    def batchUpdate(self, spreadsheetId, body):
        def execute():
            self.titles.extend(
                request["addSheet"]["properties"]["title"]
                for request in body["requests"]
            )
            return {}

        return _Request(execute)

    def values(self):
        return self.values_api


class _InitializationService:
    def __init__(self):
        self.api = _InitializationSpreadsheets()

    def spreadsheets(self):
        return self.api


def test_sheets_disabled_without_credentials(monkeypatch):
    monkeypatch.setattr(settings, "GOOGLE_SERVICE_ACCOUNT_FILE", "")
    monkeypatch.setattr(settings, "GOOGLE_SERVICE_ACCOUNT_JSON", None)
    monkeypatch.setattr(settings, "GOOGLE_SHEETS_SPREADSHEET_ID", None)

    service = GoogleSheetsService()
    assert service.initialize() is False
    assert service.status == "disabled"
    assert service.error is None


def test_initialization_creates_all_four_worksheets_with_headers(monkeypatch):
    google = types.ModuleType("google")
    google.__path__ = []
    auth = types.ModuleType("google.auth")
    auth.__path__ = []
    auth_exceptions = types.ModuleType("google.auth.exceptions")
    auth_exceptions.GoogleAuthError = type("GoogleAuthError", (Exception,), {})
    oauth2 = types.ModuleType("google.oauth2")
    oauth2.__path__ = []
    service_account = types.ModuleType("google.oauth2.service_account")
    service_account.Credentials = SimpleNamespace(
        from_service_account_info=lambda info, scopes: object()
    )
    google.auth = auth
    google.oauth2 = oauth2

    google_api = types.ModuleType("googleapiclient")
    google_api.__path__ = []
    discovery = types.ModuleType("googleapiclient.discovery")
    fake_service = _InitializationService()
    discovery.build = lambda *args, **kwargs: fake_service
    errors = types.ModuleType("googleapiclient.errors")
    errors.HttpError = type("HttpError", (Exception,), {})
    google_api.discovery = discovery
    google_api.errors = errors

    for name, module in {
        "google": google,
        "google.auth": auth,
        "google.auth.exceptions": auth_exceptions,
        "google.oauth2": oauth2,
        "google.oauth2.service_account": service_account,
        "googleapiclient": google_api,
        "googleapiclient.discovery": discovery,
        "googleapiclient.errors": errors,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)

    monkeypatch.setattr(settings, "GOOGLE_SERVICE_ACCOUNT_FILE", None)
    monkeypatch.setattr(
        settings,
        "GOOGLE_SERVICE_ACCOUNT_JSON",
        SecretStr('{"type":"service_account"}'),
    )
    monkeypatch.setattr(settings, "GOOGLE_SHEETS_SPREADSHEET_ID", "spreadsheet-id")

    service = GoogleSheetsService()
    assert service.initialize() is True
    assert service.status == "ready"
    assert set(fake_service.api.titles) == set(GoogleSheetsService.HEADERS)
    assert fake_service.api.values_api.rows == {
        title: [list(headers)]
        for title, headers in GoogleSheetsService.HEADERS.items()
    }


def test_prediction_sheet_rejects_image_paths_and_invalid_top_k():
    base = {
        "record_id": "record",
        "timestamp_utc": "2025-01-01T00:00:00+00:00",
        "image_filename": "fish.jpg",
        "model_id": "mobilenetv2",
        "species_id": 0,
        "scientific_name": "Anabas testudineus",
        "confidence": 0.9,
        "top_k_json": (
            '[{"class_id":0,"class_name":"anabas_testudineus",'
            '"scientific_name":"Anabas testudineus","confidence":0.9}]'
        ),
        "status": "success",
    }
    PredictionHistoryRow.model_validate(base)

    with pytest.raises(ValidationError):
        PredictionHistoryRow.model_validate({**base, "image_filename": "data:image/jpeg;base64,abc"})
    with pytest.raises(ValidationError):
        PredictionHistoryRow.model_validate({**base, "top_k_json": '[{"class_id":"bad"}]'})
    with pytest.raises(ValidationError):
        PredictionHistoryRow.model_validate(
            {
                **base,
                "top_k_json": (
                    '[{"class_id":0,"class_name":"anabas_testudineus",'
                    '"scientific_name":"Anabas testudineus","confidence":0.9,'
                    '"image_base64":"encoded bytes"}]'
                ),
            }
        )


def test_system_logs_reject_encoded_image_payloads():
    encoded_image = base64.b64encode(b"\xff\xd8\xff" + b"x" * 100).decode("ascii")
    with pytest.raises(ValidationError):
        SystemLogRow.model_validate(
            {
                **_log_payload(),
                "metadata_json": json.dumps({"note": encoded_image}),
            }
        )


def test_reads_are_cached_and_writes_invalidate_cache(monkeypatch):
    _install_google_error_stub(monkeypatch)
    monkeypatch.setattr(settings, "GOOGLE_SHEETS_CACHE_SECONDS", 60)
    fake_values = _FakeValues()
    service = GoogleSheetsService()
    service._status = "ready"
    service._spreadsheet_id = "test-sheet"
    service._service = _FakeService(fake_values)

    assert service.read_system_logs() == []
    assert service.read_system_logs() == []
    assert fake_values.read_calls == 1

    service.append_system_log(_log_payload("first"))
    rows = service.read_system_logs()
    assert rows[0]["message"] == "first"
    assert fake_values.read_calls == 2


def test_species_metadata_upsert_validates_class_and_uses_ttl_cache(monkeypatch):
    _install_google_error_stub(monkeypatch)
    monkeypatch.setattr(settings, "GOOGLE_SHEETS_CACHE_SECONDS", 60)
    fake_values = _FakeSpeciesValues()
    service = GoogleSheetsService()
    service._status = "ready"
    service._spreadsheet_id = "test-sheet"
    service._service = _FakeService(fake_values)

    species = GoogleSheetsService._approved_species()[0]
    payload = {
        "class_id": 0,
        "class_name": species["class_name"],
        "scientific_name": species["scientific_name"],
        "khmer_name": "ត្រី",
        "family": "Anabantidae",
        "habitat": "Freshwater",
        "description": "",
        "notes": "",
    }
    service.upsert_species_info(payload)
    service.upsert_species_info({**payload, "habitat": "River"})

    rows = service.get_species_metadata()
    assert len(rows) == 1
    assert rows[0]["habitat"] == "River"
    assert fake_values.append_calls == 1
    assert fake_values.update_calls == 1
    assert service.get_species_list() == rows
    assert fake_values.read_calls == 3

    with pytest.raises(ValueError, match="approved class-map"):
        service.upsert_species_info({**payload, "class_name": "unapproved_fish"})


def test_concurrent_writes_are_serialized(monkeypatch):
    _install_google_error_stub(monkeypatch)
    fake_values = _FakeValues()
    service = GoogleSheetsService()
    service._status = "ready"
    service._spreadsheet_id = "test-sheet"
    service._service = _FakeService(fake_values)

    with ThreadPoolExecutor(max_workers=4) as executor:
        list(executor.map(lambda index: service.append_system_log(_log_payload(str(index))), range(8)))

    assert len(fake_values.rows) == 8
    assert fake_values.max_active_writes == 1


def test_read_when_sheets_not_ready_reports_error():
    service = GoogleSheetsService()
    with pytest.raises(GoogleSheetsServiceError, match="not configured"):
        service.read_species()


def test_quota_errors_are_translated_and_marked_retryable():
    class HttpError(Exception):
        def __init__(self):
            self.resp = SimpleNamespace(status=429)

    def fail():
        raise HttpError()

    with pytest.raises(GoogleSheetsServiceError) as error:
        GoogleSheetsService._execute(_Request(fail), "append a row", HttpError)

    assert error.value.status_code == 429
    assert error.value.retryable is True
