"""Logging configuration for the FastAPI backend."""

import logging
import sys
from pathlib import Path

from .config import settings


def setup_logging() -> None:
    """Configure root logging based on settings."""
    log_file = settings.resolve(settings.LOG_FILE)
    log_file.parent.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=getattr(logging, settings.LOG_LEVEL.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[
            logging.FileHandler(log_file, encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
    )


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)
