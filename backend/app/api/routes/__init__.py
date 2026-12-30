"""API routes package."""

from . import (  # noqa: E402
    config,
    dataset,
    health,
    history,
    models,
    prediction,
    species,
)

__all__ = ["config", "dataset", "health", "history", "models", "prediction", "species"]