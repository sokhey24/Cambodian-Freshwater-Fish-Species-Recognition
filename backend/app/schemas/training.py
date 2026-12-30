"""Request and status schemas for background model training."""

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class TrainingStartRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_id: Literal["mobilenetv2", "yolov8", "yolo26"]
    epochs: int = Field(default=15, ge=1, le=100)
    batch_size: int = Field(default=16, ge=4, le=32)
    img_size: int = Field(default=224, ge=128, le=512)
    use_amp: bool = True
    seed: int = 42
    min_images_per_class: int = Field(default=10, ge=1)
    workers: int = Field(default=2, ge=0, le=4)
    skip_prepare_if_unchanged: bool = True
    quick_test: bool = False


class TrainingJobStatus(BaseModel):
    model_config = ConfigDict(extra="forbid")

    job_id: str
    model_id: Literal["mobilenetv2", "yolov8", "yolo26"]
    status: Literal["queued", "running", "cancelling", "succeeded", "failed", "cancelled"]
    current_step: str
    progress_percent: int = Field(ge=0, le=100)
    logs_tail: list[str] = Field(default_factory=list)
    metrics: dict[str, Any] | None = None
    error: str | None = None
    started_at: datetime
    finished_at: datetime | None = None
