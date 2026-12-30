"""Public FastAPI response schemas."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class APIError(BaseModel):
    error: str
    detail: str


class PredictionItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    class_id: int = Field(ge=0, le=4)
    class_name: str = Field(min_length=1, max_length=120)
    scientific_name: str = Field(min_length=1, max_length=255)
    khmer_name: str | None = Field(default=None, max_length=120)
    confidence: float = Field(ge=0, le=1)


class PredictionResponse(BaseModel):
    model_id: Literal["mobilenetv2", "yolov8", "yolo26"]
    image_filename: str
    status: Literal["success"]
    confidence: float = Field(ge=0, le=1)
    predictions: list[PredictionItem] = Field(min_length=1, max_length=5)
    sheets_logging: Literal["logged", "partial", "failed"]
    logging_errors: list[str] = Field(default_factory=list)


class SpeciesResponse(BaseModel):
    class_id: int = Field(ge=0)
    class_name: str
    scientific_name: str
    image_url: str | None = None
    khmer_name: str | None = None
    khmer_name_status: str | None = None
    taxonomy: dict[str, str] | None = None
    family: str | None = None
    habitat: str | None = None
    description: str | None = None
    notes: str | None = None
    updated_at: str | None = None


class SpeciesUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    khmer_name: str | None = Field(default=None, max_length=120)
    family: str | None = Field(default=None, max_length=120)
    habitat: str | None = Field(default=None, max_length=2000)
    description: str | None = Field(default=None, max_length=5000)
    notes: str | None = Field(default=None, max_length=5000)

    @model_validator(mode="after")
    def require_update_values(self) -> "SpeciesUpdateRequest":
        if not self.model_fields_set:
            raise ValueError("At least one species metadata field is required.")
        if any(getattr(self, field) is None for field in self.model_fields_set):
            raise ValueError("Species metadata fields cannot be null; use an empty string to clear.")
        return self


class RejectedDatasetFile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    filename: str = Field(min_length=1, max_length=255)
    reason: str = Field(min_length=1, max_length=500)


class DatasetUploadResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    saved_count: int = Field(ge=0)
    rejected_files: list[RejectedDatasetFile]
    per_class: dict[str, int]
    ready_for_training: bool
    metadata_saved: bool
    system_log_saved: bool
    warnings: list[str] = Field(default_factory=list)


class ModelResponse(BaseModel):
    id: Literal["mobilenetv2", "yolov8", "yolo26"]
    name: str
    status: Literal["loaded", "available", "not_trained", "error"]
    checkpoint: str | None = None
    device: str | None = None
    error: str | None = None


class ModelMetricsResponse(BaseModel):
    model_id: str
    accuracy: float | None = Field(default=None, ge=0, le=1)
    precision: float | None = Field(default=None, ge=0, le=1)
    recall: float | None = Field(default=None, ge=0, le=1)
    f1_score: float | None = Field(default=None, ge=0, le=1)
    inference_latency_ms_per_image: float | None = Field(default=None, ge=0)
    test_samples: int | None = Field(default=None, ge=0)
    split_manifest_sha256: str | None = None


class ModelComparisonResponse(BaseModel):
    source: Literal["google_sheets", "local_metrics"]
    models: list[ModelMetricsResponse]


class DashboardStatistics(BaseModel):
    source: Literal["google_sheets", "excel_fallback"]
    total_predictions: int = Field(ge=0)
    predictions_by_model: dict[str, int]
    predictions_by_species: dict[str, int]


class RuntimeDependencies(BaseModel):
    torch: bool
    torchvision: bool
    ultralytics: bool
    googleapiclient: bool
    cuda_available: bool


class RuntimeDiagnostics(BaseModel):
    python_executable: str
    dependencies: RuntimeDependencies
    missing_dependencies: list[str]
    google_sheets_status: str


class HealthResponse(BaseModel):
    status: Literal["ok"]
    app: str
    environment: str
    models_loaded: int = Field(ge=0)
    google_sheets: Literal["ready", "disabled", "error"]
    google_sheets_error: str | None = None
    runtime_diagnostics: RuntimeDiagnostics


class ErrorEnvelope(BaseModel):
    model_config = ConfigDict(extra="forbid")

    error: str
    detail: str
