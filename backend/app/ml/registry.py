"""Application-lifetime model discovery and caching."""

import importlib.util
import json
import logging
import threading
from pathlib import Path
from typing import Dict, List, Optional

from fastapi import HTTPException

from ..core.config import settings
from .base import BasePredictor
from .mobilenetv2_predictor import MobileNetV2Predictor
from .yolo_predictor import YoloPredictor

logger = logging.getLogger(__name__)

MODEL_IDS = ["mobilenetv2", "yolov8", "yolo26"]
MODEL_DEPENDENCIES = {
    "mobilenetv2": ("torch", "torchvision"),
    "yolov8": ("torch", "ultralytics"),
    "yolo26": ("torch", "ultralytics"),
}


class ModelRegistry:
    """Loads predictors once for an application lifespan."""

    def __init__(self) -> None:
        self.predictors: Dict[str, BasePredictor] = {}
        self.species: List[dict] = []
        self.registry_error: str | None = None
        self._loaded = False
        self._lock = threading.RLock()

    @property
    def models_loaded(self) -> int:
        with self._lock:
            return sum(predictor.loaded for predictor in self.predictors.values())

    def load_models(self) -> None:
        """Read the approved classes and load each available checkpoint exactly once."""
        with self._lock:
            if self._loaded:
                return

            try:
                with settings.CLASS_MAP_PATH.open(encoding="utf-8") as file:
                    data = json.load(file)
                species = sorted(data["classes"], key=lambda item: item["class_id"])
                if (
                    len(species) != 5
                    or [item["class_id"] for item in species] != list(range(5))
                    or len({item["class_name"] for item in species}) != 5
                ):
                    raise ValueError("class_map.json must define the five ordered approved classes.")
                self.species = species
            except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
                self.registry_error = "Approved class metadata could not be loaded."
                logger.exception("Could not load approved class metadata: %s", exc)
                self._loaded = True
                return

            for model_id in MODEL_IDS:
                model_dir = settings.models_dir_path / model_id
                checkpoint = self._find_checkpoint(model_dir)
                if model_id == "mobilenetv2":
                    predictor = MobileNetV2Predictor(
                        model_id,
                        str(checkpoint) if checkpoint else None,
                    )
                else:
                    predictor = YoloPredictor(
                        model_id,
                        str(checkpoint) if checkpoint else None,
                    )
                predictor.set_species(self.species)
                missing_package = self._missing_package(model_id) if checkpoint else None
                if missing_package:
                    predictor.last_error = (
                        f"Missing package '{missing_package}' in current Python environment."
                    )
                    predictor.load_error = predictor.last_error
                else:
                    predictor.load()
                self.predictors[model_id] = predictor
                logger.info(
                    "Model %s registered: checkpoint=%s status=%s",
                    model_id,
                    checkpoint.name if checkpoint else None,
                    predictor.status,
                )
            self._loaded = True

    @staticmethod
    def _find_checkpoint(model_dir: Path) -> Optional[Path]:
        """Prefer the canonical best checkpoint; ignore non-PyTorch artifacts."""
        if not model_dir.is_dir():
            return None
        best = model_dir / "best.pt"
        if best.is_file():
            return best
        matches = sorted(model_dir.glob("*.pt"))
        return matches[0] if matches else None

    def get(self, model_id: str) -> BasePredictor:
        with self._lock:
            if model_id not in self.predictors:
                raise HTTPException(status_code=404, detail=f"Unknown model: {model_id}")
            return self.predictors[model_id]

    def reload_model(self, model_id: str) -> bool:
        """Load a fresh checkpoint and atomically replace its cached predictor."""
        if model_id not in MODEL_IDS:
            raise ValueError(f"Unknown model: {model_id}")
        with self._lock:
            if not self._loaded:
                raise RuntimeError("Model registry has not completed initialization.")
            if not self.species:
                raise RuntimeError("Approved species metadata is unavailable.")

            model_dir = settings.models_dir_path / model_id
            checkpoint = self._find_checkpoint(model_dir)
            if checkpoint is None:
                raise FileNotFoundError(f"No checkpoint is available for {model_id}.")
            if model_id == "mobilenetv2":
                predictor = MobileNetV2Predictor(model_id, str(checkpoint))
            else:
                predictor = YoloPredictor(model_id, str(checkpoint))
            predictor.set_species(self.species)
            missing_package = self._missing_package(model_id)
            if missing_package:
                predictor.last_error = (
                    f"Missing package '{missing_package}' in current Python environment."
                )
                predictor.load_error = predictor.last_error
                self.predictors[model_id] = predictor
                raise RuntimeError(predictor.last_error)
            if not predictor.load():
                self.predictors[model_id] = predictor
                raise RuntimeError(
                    predictor.last_error
                    or predictor.load_error
                    or f"Could not load the {model_id} checkpoint."
                )
            self.predictors[model_id] = predictor
            logger.info("Model %s hot-reloaded from %s", model_id, checkpoint)
            return True

    @staticmethod
    def _missing_package(model_id: str) -> str | None:
        for package in MODEL_DEPENDENCIES[model_id]:
            try:
                if importlib.util.find_spec(package) is None:
                    return package
            except (ImportError, ValueError):
                return package
        return None

    def list_models(self) -> List[Dict]:
        with self._lock:
            return [
                {
                    "id": model_id,
                    "name": model_id.upper() if model_id != "mobilenetv2" else "MobileNetV2",
                    "status": self.predictors[model_id].status,
                    "checkpoint": self.predictors[model_id].checkpoint_path,
                    "device": self.predictors[model_id].device_name,
                    "error": (
                        self.predictors[model_id].last_error
                        or self.predictors[model_id].load_error
                    ),
                }
                for model_id in MODEL_IDS
                if model_id in self.predictors
            ]
