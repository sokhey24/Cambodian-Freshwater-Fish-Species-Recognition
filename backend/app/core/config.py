"""Application configuration driven by .env via pydantic-settings."""

from pathlib import Path
from typing import List

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def _find_project_root() -> Path:
    """Walk up from this file until a marker directory is found."""
    current = Path(__file__).resolve().parent
    for parent in [current, *current.parents]:
        if (parent / "dataset" / "metadata" / "class_map.json").exists():
            return parent
    # Fallback: two levels up from backend/app/core -> project root
    return Path(__file__).resolve().parents[3]


PROJECT_ROOT: Path = _find_project_root()


class Settings(BaseSettings):
    """All settings come from .env, with sensible defaults."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # --- Application ---
    APP_NAME: str = "Cambodian Freshwater Fish Recognition System"
    APP_ENV: str = "development"
    DEBUG: bool = True
    HOST: str = "127.0.0.1"
    PORT: int = 8000
    CORS_ORIGINS: str | list[str] = "http://localhost:5500,http://127.0.0.1:5500"

    # --- Paths (relative to PROJECT_ROOT) ---
    PROJECT_ROOT: Path = PROJECT_ROOT
    DATA_DIR: str = "dataset"
    DATABASE_DIR: str = "database"
    MODELS_DIR: str = "models"
    RESULTS_DIR: str = "results"
    STORAGE_DIR: str = "storage"
    LOG_FILE: str = "logs/app.log"

    # --- Excel database ---
    DATABASE_FILE: str = "database/fish_recognition_database.xlsx"
    BACKUP_DIR: str = "database/backups"
    BACKUP_BEFORE_WRITE: bool = True
    DB_LOCK_TIMEOUT_SECONDS: int = 10

    # --- Google Sheets ---
    GOOGLE_SHEETS_SPREADSHEET_ID: str | None = None
    GOOGLE_SERVICE_ACCOUNT_FILE: str | None = None
    GOOGLE_SERVICE_ACCOUNT_JSON: SecretStr | None = Field(default=None, repr=False)
    GOOGLE_SHEETS_CACHE_SECONDS: int = Field(default=15, ge=0)

    # --- Upload security ---
    MAX_UPLOAD_MB: int = 10
    ALLOWED_IMAGE_EXTENSIONS: str = ".jpg,.jpeg,.png"
    MAX_IMAGE_DIMENSION_PIXELS: int = 12000
    PILLOW_MAX_IMAGE_PIXELS: int = 89000000

    # --- Defaults / XAI ---
    DEFAULT_MODEL: str = "mobilenetv2"
    AUTO_LOAD_MODELS: bool = False
    ENABLE_XAI: bool = False
    LOG_LEVEL: str = "INFO"

    # --- Species library ---
    CLASS_MAP_PATH: Path = PROJECT_ROOT / "dataset" / "metadata" / "class_map.json"

    # --- XAI output ---
    XAI_OUTPUT_DIR: str = "results/xai"

    # --- Reproducibility / training defaults (used by training, harmless here) ---
    GLOBAL_SEED: int = 42
    DEFAULT_IMAGE_SIZE: int = 224
    DEFAULT_BATCH_SIZE: int = 16

    @field_validator("CORS_ORIGINS", mode="before")
    @classmethod
    def split_cors_origins(cls, v):
        if isinstance(v, str):
            return [o.strip() for o in v.split(",") if o.strip()]
        return v

    @property
    def cors_origins_list(self) -> List[str]:
        if isinstance(self.CORS_ORIGINS, str):
            return [o.strip() for o in self.CORS_ORIGINS.split(",") if o.strip()]
        return list(self.CORS_ORIGINS)

    @property
    def allowed_extensions_list(self) -> List[str]:
        return [e.strip().lower() for e in self.ALLOWED_IMAGE_EXTENSIONS.split(",") if e.strip()]

    # --- Path helpers (resolved against PROJECT_ROOT) ---
    def resolve(self, value: str | Path) -> Path:
        """Resolve a configured path relative to PROJECT_ROOT if not absolute."""
        p = Path(value)
        return p if p.is_absolute() else self.PROJECT_ROOT / p

    @property
    def database_file_path(self) -> Path:
        return self.resolve(self.DATABASE_FILE)

    @property
    def backup_dir_path(self) -> Path:
        return self.resolve(self.BACKUP_DIR)

    @property
    def data_dir_path(self) -> Path:
        return self.resolve(self.DATA_DIR)

    @property
    def models_dir_path(self) -> Path:
        return self.resolve(self.MODELS_DIR)

    @property
    def results_dir_path(self) -> Path:
        return self.resolve(self.RESULTS_DIR)

    @property
    def storage_dir_path(self) -> Path:
        return self.resolve(self.STORAGE_DIR)

    @property
    def uploads_dir_path(self) -> Path:
        return self.resolve(self.STORAGE_DIR) / "uploads"

    @property
    def metrics_dir_path(self) -> Path:
        return self.resolve(self.RESULTS_DIR) / "metrics"

    @property
    def graphs_dir_path(self) -> Path:
        return self.resolve(self.RESULTS_DIR) / "graphs"

    @property
    def confusion_matrices_dir_path(self) -> Path:
        return self.resolve(self.RESULTS_DIR) / "confusion_matrices"

    @property
    def xai_dir_path(self) -> Path:
        return self.resolve(self.XAI_OUTPUT_DIR)


settings = Settings()
