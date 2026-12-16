"""SQLAlchemy database engine and helpers for Smart WMS ML Service."""

from __future__ import annotations

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

from app.config import Settings, get_settings


def create_db_engine(settings: Settings | None = None) -> Engine:
    cfg = settings or get_settings()
    if not cfg.database_url:
        raise RuntimeError("DATABASE_URL is not configured in ml_service/.env")
    return create_engine(
        cfg.database_url,
        pool_pre_ping=True,
        pool_size=5,
        max_overflow=5,
    )


def get_database_size_mb(engine: Engine) -> float:
    with engine.connect() as conn:
        size_mb = conn.execute(
            text("SELECT round(pg_database_size(current_database()) / 1024.0 / 1024.0, 2)")
        ).scalar()
    return float(size_mb or 0.0)
