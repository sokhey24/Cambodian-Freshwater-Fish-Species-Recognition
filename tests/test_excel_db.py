"""Tests for ExcelDB persistence."""
from pathlib import Path

import pytest

from backend.app.services.excel_db import ExcelDB


@pytest.fixture
def db(tmp_path: Path) -> ExcelDB:
    return ExcelDB(db_path=tmp_path / "history.xlsx", backup_dir=tmp_path / "backups")


def test_workbook_auto_created(tmp_path: Path):
    db = ExcelDB(db_path=tmp_path / "history.xlsx", backup_dir=tmp_path / "backups")
    db.read_history()
    assert (tmp_path / "history.xlsx").exists()


def test_append_and_read(db: ExcelDB):
    db.append_record(
        {"id": "1", "image": "a.jpg", "model_id": "mobilenetv2",
         "species": "Anabas testudineus", "confidence": 0.91, "status": "success"}
    )
    records = db.read_history()
    assert len(records) == 1
    assert records[0]["species"] == "Anabas testudineus"
    assert records[0]["confidence"] == 0.91


def test_multiple_records(db: ExcelDB):
    for i in range(5):
        db.append_record({"id": str(i), "image": f"img{i}.jpg",
                          "species": f"sp{i}", "status": "success"})
    records = db.read_history()
    assert len(records) == 5


def test_stats_counts_species(db: ExcelDB):
    db.append_record({"species": "A"})
    db.append_record({"species": "A"})
    db.append_record({"species": "B"})
    stats = db.stats()
    assert stats["total"] == 3
    assert stats["A"] == 2
    assert stats["B"] == 1


def test_backup_created_before_write(db: ExcelDB):
    db.append_record({"id": "1"})
    backups = list((db.backup_dir).glob("*.xlsx"))
    assert len(backups) == 1


def test_empty_history_returns_empty(tmp_path: Path):
    db = ExcelDB(db_path=tmp_path / "empty.xlsx", backup_dir=tmp_path / "b")
    assert db.read_history() == []
