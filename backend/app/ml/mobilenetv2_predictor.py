"""Cached PyTorch/Torchvision MobileNetV2 inference."""

import logging
import pickle
from pathlib import Path
from typing import Dict, Optional

from .base import BasePredictor
from ..utils.preprocessing import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    preprocess_mobilenetv2,
)

logger = logging.getLogger(__name__)


class MobileNetV2Predictor(BasePredictor):
    """Load the checkpoint once and run real inference on subsequent requests."""

    def __init__(self, model_id: str, checkpoint_path: Optional[str] = None) -> None:
        super().__init__(model_id, checkpoint_path)
        self.device = None
        self.image_size = 224

    def load(self) -> bool:
        if not self.checkpoint_path or not Path(self.checkpoint_path).is_file():
            self.loaded = False
            self.model = None
            self.load_error = None
            self.last_error = None
            return False

        try:
            import torch
            from torch import nn
            from torchvision.models import mobilenet_v2

            checkpoint = torch.load(
                self.checkpoint_path,
                map_location="cpu",
                weights_only=True,
            )
            if not isinstance(checkpoint, dict):
                raise ValueError("Checkpoint metadata must be a mapping.")
            expected_map = {
                item["class_name"]: item["class_id"]
                for item in self._species
            }
            if (
                checkpoint.get("model_id") != self.model_id
                or checkpoint.get("class_names") != self._class_names
                or checkpoint.get("class_to_idx") != expected_map
                or checkpoint.get("num_classes") != len(self._class_names)
                or len(self._class_names) != 5
            ):
                raise ValueError("Checkpoint metadata does not match class_map.json.")

            normalization = checkpoint.get("normalization", {})
            if (
                tuple(normalization.get("mean", ())) != IMAGENET_MEAN
                or tuple(normalization.get("std", ())) != IMAGENET_STD
            ):
                raise ValueError("Checkpoint image normalization does not match the serving pipeline.")

            image_size = checkpoint.get("image_size", 224)
            if not isinstance(image_size, int) or image_size < 1:
                raise ValueError("Checkpoint has an invalid image_size.")

            model = mobilenet_v2(weights=None)
            model.classifier[1] = nn.Linear(
                model.classifier[1].in_features,
                len(self._class_names),
            )
            model.load_state_dict(checkpoint["model_state_dict"], strict=True)
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.model = model.to(self.device).eval()
            self.image_size = image_size
            self.loaded = True
            self.load_error = None
            self.last_error = None
            logger.info("Loaded %s checkpoint on %s.", self.model_id, self.device)
            return True
        except ModuleNotFoundError as exc:
            self.model = None
            self.loaded = False
            package = exc.name or "unknown"
            self.last_error = (
                f"Missing package '{package}' in current Python environment."
            )
            self.load_error = self.last_error
            logger.warning("Could not load MobileNetV2 dependency: %s", self.last_error)
            return False
        except (
            ImportError,
            OSError,
            pickle.UnpicklingError,
            RuntimeError,
            ValueError,
            KeyError,
            TypeError,
        ) as exc:
            self.model = None
            self.loaded = False
            self.load_error = "MobileNetV2 checkpoint could not be loaded."
            self.last_error = self.load_error
            logger.exception("Could not load MobileNetV2 checkpoint: %s", exc)
            return False

    def predict(self, image_path: str, top_k: int = 5) -> Dict:
        if not self.loaded or self.model is None or self.device is None:
            return {
                "model_id": self.model_id,
                "status": "not_trained",
                "error": "model_not_trained",
                "message": "No valid trained PyTorch checkpoint is available.",
                "predictions": [],
            }
        if not 1 <= top_k <= len(self._class_names):
            raise ValueError("top_k must be between 1 and the number of approved classes.")

        import torch

        tensor = preprocess_mobilenetv2(
            image_path,
            size=(self.image_size, self.image_size),
        ).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            probabilities = torch.softmax(self.model(tensor), dim=1)[0]
            scores, indices = torch.topk(probabilities, k=top_k)

        predictions = []
        for score, index in zip(scores.cpu().tolist(), indices.cpu().tolist()):
            species = self._species[index]
            predictions.append(
                {
                    "class_id": species["class_id"],
                    "class_name": species["class_name"],
                    "scientific_name": species["scientific_name"],
                    "confidence": float(score),
                }
            )
        return {
            "model_id": self.model_id,
            "status": "success",
            "predictions": predictions,
        }
