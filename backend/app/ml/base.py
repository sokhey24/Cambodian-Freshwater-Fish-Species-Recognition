"""Base predictor interface for ML models."""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional


class BasePredictor(ABC):
    """Abstract base class for all model predictors."""

    def __init__(self, model_id: str, checkpoint_path: Optional[str] = None) -> None:
        self.model_id = model_id
        self.checkpoint_path = checkpoint_path
        self.loaded = False
        self.model: Any = None
        self._class_names: List[str] = []
        self._species: list[dict] = []
        self.load_error: str | None = None
        self.last_error: str | None = None

    def set_class_names(self, names: List[str]) -> None:
        """Attach the ordered class names produced by the training pipeline."""
        self._class_names = list(names)

    def set_species(self, species: list[dict]) -> None:
        """Attach metadata in the class-id order used by the training manifest."""
        self._species = sorted(species, key=lambda item: item["class_id"])
        self.set_class_names([item["class_name"] for item in self._species])

    @abstractmethod
    def load(self) -> bool:
        """Load model weights. Returns True on success."""

    @abstractmethod
    def predict(self, image_path: str, top_k: int = 5) -> Dict:
        """Run inference on an image and return a structured result."""

    @property
    def status(self) -> str:
        if self.loaded:
            return "loaded"
        if self.load_error:
            return "error"
        if self.checkpoint_path:
            return "available"
        return "not_trained"

    @property
    def device_name(self) -> str | None:
        device = getattr(self, "device", None)
        return str(device) if device is not None else None

    def class_names(self) -> List[str]:
        return list(self._class_names)
