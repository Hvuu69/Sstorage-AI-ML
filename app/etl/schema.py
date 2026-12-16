"""Database DDL and DataFrame contract for wms_ml normalized demand data."""

from __future__ import annotations

import pandas as pd
from sqlalchemy import text
from sqlalchemy.engine import Engine

REQUIRED_COLUMNS: tuple[str, ...] = (
    "date",
    "sku_id",
    "warehouse_id",
    "inbound_qty",
    "outbound_qty",
    "closing_stock",
    "source_dataset",
)

ALL_COLUMNS: tuple[str, ...] = (
    *REQUIRED_COLUMNS,
    "category",
    "unit_price",
    "is_promotion",
    "is_stock_simulated",
)

VALID_SOURCES: frozenset[str] = frozenset(
    {"demand_forecasting", "m5", "favorita", "wms_live"}
)


def init_ml_etl_schema(engine: Engine, schema: str = "wms_ml") -> None:
    """Create the wms_ml schema, normalized daily demand table, and ETL audit log."""
    ddl_statements = [
        f'CREATE SCHEMA IF NOT EXISTS "{schema}"',
        f"""
        CREATE TABLE IF NOT EXISTS "{schema}".inventory_daily_demand (
            date DATE NOT NULL,
            sku_id TEXT NOT NULL,
            warehouse_id TEXT NOT NULL,
            inbound_qty DOUBLE PRECISION NOT NULL CHECK (inbound_qty >= 0),
            outbound_qty DOUBLE PRECISION NOT NULL CHECK (outbound_qty >= 0),
            closing_stock DOUBLE PRECISION NOT NULL CHECK (closing_stock >= 0),
            source_dataset TEXT NOT NULL CHECK (
                source_dataset IN ('demand_forecasting', 'm5', 'favorita', 'wms_live')
            ),
            category TEXT,
            unit_price DOUBLE PRECISION CHECK (unit_price IS NULL OR unit_price >= 0),
            is_promotion BOOLEAN NOT NULL DEFAULT FALSE,
            is_stock_simulated BOOLEAN NOT NULL DEFAULT FALSE,
            ingested_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            PRIMARY KEY (source_dataset, warehouse_id, sku_id, date)
        )
        """,
        f"""
        CREATE INDEX IF NOT EXISTS idx_daily_demand_sku_wh_date
            ON "{schema}".inventory_daily_demand (sku_id, warehouse_id, date)
        """,
        f"""
        CREATE INDEX IF NOT EXISTS idx_daily_demand_wh_date
            ON "{schema}".inventory_daily_demand (warehouse_id, date)
        """,
        f"""
        CREATE INDEX IF NOT EXISTS idx_daily_demand_source_date
            ON "{schema}".inventory_daily_demand (source_dataset, date)
        """,
        f"""
        CREATE TABLE IF NOT EXISTS "{schema}".etl_runs (
            id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
            run_id TEXT NOT NULL UNIQUE,
            status TEXT NOT NULL CHECK (status IN ('RUNNING', 'SUCCESS', 'FAILED')),
            sources_processed TEXT[] NOT NULL DEFAULT '{{}}',
            rows_extracted BIGINT NOT NULL DEFAULT 0,
            rows_loaded BIGINT NOT NULL DEFAULT 0,
            rows_dropped BIGINT NOT NULL DEFAULT 0,
            db_size_mb DOUBLE PRECISION,
            details_json JSONB NOT NULL DEFAULT '{{}}'::jsonb,
            error_message TEXT,
            started_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            finished_at TIMESTAMPTZ
        )
        """,
    ]

    with engine.begin() as conn:
        for stmt in ddl_statements:
            conn.execute(text(stmt))


def validate_normalized_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Validate and enforce exact schema types, non-null core keys, and non-negative quantities."""
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required normalized columns: {missing}")

    out = df.copy()

    # Ensure optional columns exist
    if "category" not in out.columns:
        out["category"] = None
    if "unit_price" not in out.columns:
        out["unit_price"] = None
    if "is_promotion" not in out.columns:
        out["is_promotion"] = False
    if "is_stock_simulated" not in out.columns:
        out["is_stock_simulated"] = False

    # Parse dates strictly and drop invalid/missing dates or keys
    out["date"] = pd.to_datetime(out["date"], errors="coerce").dt.date
    out["sku_id"] = out["sku_id"].astype("string").str.strip()
    out["warehouse_id"] = out["warehouse_id"].astype("string").str.strip()
    out["source_dataset"] = out["source_dataset"].astype("string").str.strip()

    valid_mask = (
        out["date"].notna()
        & out["sku_id"].notna()
        & (out["sku_id"] != "")
        & out["warehouse_id"].notna()
        & (out["warehouse_id"] != "")
        & out["source_dataset"].isin(VALID_SOURCES)
    )
    out = out.loc[valid_mask].copy()

    # Numeric sanitization: fill missing with 0 and clip negatives to 0
    for col in ("inbound_qty", "outbound_qty", "closing_stock"):
        out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0.0).clip(lower=0.0).astype(float)

    out["unit_price"] = pd.to_numeric(out["unit_price"], errors="coerce")
    out.loc[out["unit_price"] < 0, "unit_price"] = None

    out["is_promotion"] = out["is_promotion"].fillna(False).astype(bool)
    out["is_stock_simulated"] = out["is_stock_simulated"].fillna(False).astype(bool)
    out["category"] = out["category"].astype("object").where(out["category"].notna(), None)

    # Deduplicate by composite primary key (aggregate quantities, keep latest closing stock)
    key_cols = ["source_dataset", "warehouse_id", "sku_id", "date"]
    if out.duplicated(subset=key_cols).any():
        out = (
            out.groupby(key_cols, as_index=False, sort=True)
            .agg(
                inbound_qty=("inbound_qty", "sum"),
                outbound_qty=("outbound_qty", "sum"),
                closing_stock=("closing_stock", "last"),
                category=("category", "first"),
                unit_price=("unit_price", "mean"),
                is_promotion=("is_promotion", "max"),
                is_stock_simulated=("is_stock_simulated", "max"),
            )
        )

    out = out.sort_values(key_cols).reset_index(drop=True)
    return out[list(ALL_COLUMNS)]
