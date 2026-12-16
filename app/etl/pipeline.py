"""ETL pipeline orchestrator: extract, normalize, validate, and upsert into Supabase wms_ml."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import pandas as pd
from psycopg2.extras import execute_values
from sqlalchemy import text
from sqlalchemy.engine import Engine

from app.config import Settings, get_settings
from app.db import create_db_engine, get_database_size_mb
from app.etl.extractors import (
    extract_demand_forecasting,
    extract_favorita,
    extract_m5,
    extract_wms_live,
)
from app.etl.schema import ALL_COLUMNS, init_ml_etl_schema

DEFAULT_SOURCES: tuple[str, ...] = ("demand_forecasting", "m5", "favorita")


def upsert_daily_demand(
    engine: Engine,
    df: pd.DataFrame,
    schema: str = "wms_ml",
    batch_size: int = 5000,
) -> int:
    """Idempotently bulk-upsert normalized rows into wms_ml.inventory_daily_demand."""
    if df.empty:
        return 0

    cols = list(ALL_COLUMNS)
    col_list_sql = ", ".join(cols)
    insert_sql = f"""
        INSERT INTO "{schema}".inventory_daily_demand ({col_list_sql})
        VALUES %s
        ON CONFLICT (source_dataset, warehouse_id, sku_id, date)
        DO UPDATE SET
            inbound_qty = EXCLUDED.inbound_qty,
            outbound_qty = EXCLUDED.outbound_qty,
            closing_stock = EXCLUDED.closing_stock,
            category = EXCLUDED.category,
            unit_price = EXCLUDED.unit_price,
            is_promotion = EXCLUDED.is_promotion,
            is_stock_simulated = EXCLUDED.is_stock_simulated,
            ingested_at = NOW()
    """

    # Convert DataFrame to Python-native tuples (replacing NaN with None for SQL NULL)
    clean_df = df[cols].copy()
    records = []
    for row in clean_df.itertuples(index=False, name=None):
        records.append(
            tuple(
                None if (isinstance(v, float) and pd.isna(v)) else v
                for v in row
            )
        )

    raw_conn = engine.raw_connection()
    loaded = 0
    try:
        with raw_conn.cursor() as cur:
            for start in range(0, len(records), batch_size):
                batch = records[start : start + batch_size]
                execute_values(cur, insert_sql, batch, page_size=min(batch_size, 2000))
                loaded += len(batch)
        raw_conn.commit()
    except Exception:
        raw_conn.rollback()
        raise
    finally:
        raw_conn.close()

    return loaded


def run_etl_pipeline(
    sources: Sequence[str] = DEFAULT_SOURCES,
    settings: Settings | None = None,
    engine: Engine | None = None,
    m5_max_series: int = 100,
    m5_window_days: int = 365,
    favorita_max_series: int = 100,
    favorita_window_days: int = 365,
    dry_run: bool = False,
) -> dict:
    """Run the complete ETL pipeline across the selected raw datasets and record audit metrics."""
    cfg = settings or get_settings()
    raw_dir: Path = cfg.raw_data_dir
    run_id = f"etl-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:8]}"

    own_engine = engine is None and not dry_run
    db_engine = engine or (None if dry_run else create_db_engine(cfg))

    if db_engine is not None:
        init_ml_etl_schema(db_engine, schema=cfg.ml_schema)
        size_before_mb = get_database_size_mb(db_engine)
        if size_before_mb >= cfg.max_db_size_mb:
            raise RuntimeError(
                f"Supabase DB size ({size_before_mb} MB) already reached safety limit ({cfg.max_db_size_mb} MB)."
            )
        with db_engine.begin() as conn:
            conn.execute(
                text(
                    f"""
                    INSERT INTO "{cfg.ml_schema}".etl_runs
                        (run_id, status, sources_processed, db_size_mb)
                    VALUES (:run_id, 'RUNNING', :sources, :db_size_mb)
                    """
                ),
                {"run_id": run_id, "sources": list(sources), "db_size_mb": size_before_mb},
            )
    else:
        size_before_mb = None

    per_source_stats: dict[str, dict] = {}
    total_extracted = 0
    total_loaded = 0
    total_dropped = 0

    try:
        for src in sources:
            if src == "demand_forecasting":
                df, stats = extract_demand_forecasting(raw_dir)
            elif src == "m5":
                df, stats = extract_m5(
                    raw_dir, max_series=m5_max_series, window_days=m5_window_days
                )
            elif src == "favorita":
                df, stats = extract_favorita(
                    raw_dir, max_series=favorita_max_series, window_days=favorita_window_days
                )
            elif src == "wms_live":
                if db_engine is None:
                    raise RuntimeError("Source 'wms_live' requires an active database engine.")
                df, stats = extract_wms_live(db_engine, window_days=m5_window_days)
            else:
                raise ValueError(f"Unsupported ETL source: {src}")

            total_extracted += int(stats.get("raw_rows", len(df)))
            total_dropped += int(stats.get("dropped_rows", 0))

            if db_engine is not None and not dry_run:
                loaded = upsert_daily_demand(db_engine, df, schema=cfg.ml_schema)
            else:
                loaded = len(df)

            stats["loaded_rows"] = loaded
            total_loaded += loaded
            per_source_stats[src] = stats

        size_after_mb = get_database_size_mb(db_engine) if db_engine is not None else None
        summary = {
            "run_id": run_id,
            "status": "SUCCESS",
            "sources": list(sources),
            "rows_extracted": total_extracted,
            "rows_loaded": total_loaded,
            "rows_dropped": total_dropped,
            "db_size_before_mb": size_before_mb,
            "db_size_after_mb": size_after_mb,
            "per_source": per_source_stats,
        }

        if db_engine is not None:
            with db_engine.begin() as conn:
                conn.execute(
                    text(
                        f"""
                        UPDATE "{cfg.ml_schema}".etl_runs
                        SET status = 'SUCCESS',
                            rows_extracted = :rows_extracted,
                            rows_loaded = :rows_loaded,
                            rows_dropped = :rows_dropped,
                            db_size_mb = :db_size_mb,
                            details_json = CAST(:details_json AS jsonb),
                            finished_at = NOW()
                        WHERE run_id = :run_id
                        """
                    ),
                    {
                        "run_id": run_id,
                        "rows_extracted": total_extracted,
                        "rows_loaded": total_loaded,
                        "rows_dropped": total_dropped,
                        "db_size_mb": size_after_mb,
                        "details_json": json.dumps(per_source_stats),
                    },
                )

        return summary
    except Exception as exc:
        if db_engine is not None:
            with db_engine.begin() as conn:
                conn.execute(
                    text(
                        f"""
                        UPDATE "{cfg.ml_schema}".etl_runs
                        SET status = 'FAILED',
                            error_message = :error_message,
                            finished_at = NOW()
                        WHERE run_id = :run_id
                        """
                    ),
                    {"run_id": run_id, "error_message": str(exc)},
                )
        raise
    finally:
        if own_engine and db_engine is not None:
            db_engine.dispose()


if __name__ == "__main__":
    result = run_etl_pipeline()
    print(json.dumps(result, indent=2, default=str))
