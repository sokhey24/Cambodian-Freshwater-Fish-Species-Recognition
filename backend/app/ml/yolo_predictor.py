"""Cached Ultralytics classification inference for YOLOv8 and YOLO26."""

import logging
from pathlib import Path
from typing import Dict, Optional

from .base import BasePredictor
from ..utils.preprocessing import prepare_yolo_image

logger = logging.getLogger(__name__)


class YoloPredictor(BasePredictor):
    """Load a trained Ultralytics classifier once and serve real predictions."""

    def __init__(self, model_id: str, checkpoint_path: Optional[str] = None) -> None:
        super().__init__(model_id=model_id, checkpoint_path=checkpoint_path)
        self.device: str | None = None

    def load(self) -> bool:
        path = Path(self.checkpoint_path) if self.checkpoint_path else None
        if path is None or not path.is_file():
            self.loaded = False
            self.model = None
            self.load_error = None
            return False

        try:
            import torch
            from ultralytics import YOLO

            model = YOLO(str(path))
            names = model.names
            ordered_names = (
                [names[index] for index in range(len(names))]
                if isinstance(names, dict)
                else list(names)
            )
            expected_names = [item["class_name"] for item in self._species]
            if len(expected_names) != 5 or ordered_names != expected_names:
                raise ValueError("YOLO checkpoint classes do not match class_map.json.")

            self.device = "0" if torch.cuda.is_available() else "cpu"
            self.model = model
            self.loaded = True
            self.load_error = None
            logger.info("Loaded %s checkpoint for device %s.", self.model_id, self.device)
            return True
        except ModuleNotFoundError as exc:
            self.model = None
            self.loaded = False
            package = exc.name or "unknown"
            self.load_error = (
                f"Missing package '{package}' in current Python environment."
            )
            logger.exception("Could not load %s dependency: %s", self.model_id, exc)
            return False
        except (ImportError, OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
            self.model = None
            self.loaded = False
            self.load_error = f"{self.model_id} checkpoint could not be loaded."
            logger.exception("Could not load %s checkpoint: %s", self.model_id, exc)
            return False

    def predict(self, image_path: str, top_k: int = 5) -> Dict:
        if not self.loaded or self.model is None:
            return {
                "model_id": self.model_id,
                "status": "not_trained",
                "error": "model_not_trained",
                "message": f"No valid trained {self.model_id} checkpoint is available.",
                "predictions": [],
            }
        if not 1 <= top_k <= len(self._species):
            raise ValueError("top_k must be between 1 and the number of approved classes.")

        image = prepare_yolo_image(image_path)
        results = self.model.predict(
            source=image,
            device=self.device,
            verbose=False,
        )
        if not results or results[0].probs is None:
            raise RuntimeError(f"{self.model_id} returned no classification probabilities.")

        probabilities = results[0].probs.data.detach().cpu().tolist()
        ranked = sorted(
            enumerate(probabilities),
            key=lambda item: item[1],
            reverse=True,
        )[:top_k]
        predictions = []
        for class_id, confidence in ranked:
            species = self._species[class_id]
            predictions.append(
                {
                    "class_id": species["class_id"],
                    "class_name": species["class_name"],
                    "scientific_name": species["scientific_name"],
                    "confidence": float(confidence),
                }
            )
        return {
            "model_id": self.model_id,
            "status": "success",
            "predictions": predictions,
        }
