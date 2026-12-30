"""Excel-backed prediction-history database with timestamped backups."""

import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import filelock
import openpyxl

from ..core.config import settings


class ExcelDB:
    """Small Excel workbook storing prediction-history records.

    Auto-creates the workbook on first write. Creates a timestamped backup in
    database/backups/ before every write when BACKUP_BEFORE_WRITE is enabled.
    Uses filelock for concurrent-write safety.
    """

    HEADERS = [
        "id",
        "timestamp",
        "image",
        "model_id",
        "species",
        "confidence",
        "status",
    ]

    def __init__(
        self,
        db_path: Path | None = None,
        backup_dir: Path | None = None,
    ) -> None:
        self.db_path = Path(db_path) if db_path else settings.database_file_path
        self.backup_dir = Path(backup_dir) if backup_dir else settings.backup_dir_path
        self.lock = filelock.FileLock(
            str(self.db_path) + ".lock", timeout=settings.DB_LOCK_TIMEOUT_SECONDS
        )
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

    def _ensure_workbook(self) -> None:
        if not self.db_path.exists():
            wb = openpyxl.Workbook()
            ws = wb.active
            ws.title = "history"
            ws.append(self.HEADERS)
            wb.save(self.db_path)

    def _backup(self) -> Path | None:
        """Create a timestamped copy of the current workbook. Returns its path."""
        if not settings.BACKUP_BEFORE_WRITE or not self.db_path.exists():
            return None
        self.backup_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        backup_path = self.backup_dir / f"{self.db_path.stem}_{stamp}{self.db_path.suffix}"
        shutil.copy2(self.db_path, backup_path)
        return backup_path

    def append_record(self, record: Dict[str, Any]) -> None:
        """Append one prediction-history record (with backup before write)."""
        self._ensure_workbook()
        self._backup()
        with self.lock:
            wb = openpyxl.load_workbook(self.db_path)
            ws = wb.active
            row = [
                record.get("id", ""),
                record.get("timestamp", datetime.now().isoformat()),
                record.get("image", ""),
                record.get("model_id", ""),
                record.get("species", ""),
                record.get("confidence", ""),
                record.get("status", ""),
            ]
            ws.append(row)
            wb.save(self.db_path)

    def read_history(self) -> List[Dict[str, Any]]:
        """Return all prediction-history records as a list of dicts."""
        self._ensure_workbook()
        with self.lock:
            wb = openpyxl.load_workbook(self.db_path)
            ws = wb.active
            rows = list(ws.iter_rows(values_only=True))
        if not rows:
            return []
        headers = [str(h) for h in rows[0]]
        records: List[Dict[str, Any]] = []
        for row in rows[1:]:
            if all(cell is None for cell in row):
                continue
            records.append(dict(zip(headers, row)))
        return records

    def stats(self) -> Dict[str, int]:
        """Return per-species counts plus total."""
        records = self.read_history()
        counts: Dict[str, int] = {"total": len(records)}
        for r in records:
            sp = r.get("species") or "unknown"
            counts[sp] = counts.get(sp, 0) + 1
        return counts
