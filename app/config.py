"""Centralized configuration for Smart WMS ML Service."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

from dotenv import load_dotenv

ML_SERVICE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = ML_SERVICE_ROOT.parent
DEFAULT_RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
DEFAULT_ARTIFACTS_DIR = ML_SERVICE_ROOT / "artifacts"

load_dotenv(ML_SERVICE_ROOT / ".env")


@dataclass(frozen=True)
class Settings:
    database_url: str
    ml_schema: str = "wms_ml"
    raw_data_dir: Path = DEFAULT_RAW_DATA_DIR
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR
    max_db_size_mb: float = 450.0  # Safety threshold below Supabase 500MB free tier

    @property
    def masked_database_url(self) -> str:
        parsed = urlparse(self.database_url)
        host = parsed.hostname or "unknown"
        port = parsed.port or 5432
        db = (parsed.path or "").lstrip("/")
        user = parsed.username or "unknown"
        return f"{parsed.scheme}://{user}:***@{host}:{port}/{db}"


def get_settings() -> Settings:
    database_url = os.getenv("DATABASE_URL", "")
    ml_schema = os.getenv("ML_DB_SCHEMA", "wms_ml")
    raw_dir = Path(os.getenv("RAW_DATA_DIR", str(DEFAULT_RAW_DATA_DIR)))
    artifacts_dir = Path(os.getenv("ARTIFACTS_DIR", str(DEFAULT_ARTIFACTS_DIR)))
    return Settings(
        database_url=database_url,
        ml_schema=ml_schema,
        raw_data_dir=raw_dir,
        artifacts_dir=artifacts_dir,
    )
