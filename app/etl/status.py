"""Read-only ETL status & Supabase data integrity verifier for wms_ml."""

from __future__ import annotations

from sqlalchemy import text
from sqlalchemy.engine import Engine

from app.db import get_database_size_mb


def get_etl_status(engine: Engine, schema: str = "wms_ml") -> dict:
    """Return latest ETL runs, per-source table counts/date spans, integrity checks, and DB size."""
    with engine.connect() as conn:
        per_source_rows = conn.execute(
            text(
                f"""
                SELECT
                    source_dataset,
                    COUNT(*) AS row_count,
                    COUNT(DISTINCT sku_id) AS unique_skus,
                    COUNT(DISTINCT warehouse_id) AS unique_warehouses,
                    MIN(date) AS min_date,
                    MAX(date) AS max_date,
                    SUM(CASE WHEN inbound_qty < 0 OR outbound_qty < 0 OR closing_stock < 0 THEN 1 ELSE 0 END) AS negative_rows
                FROM "{schema}".inventory_daily_demand
                GROUP BY source_dataset
                ORDER BY source_dataset
                """
            )
        ).mappings().all()

        table_size = conn.execute(
            text(
                f"""
                SELECT pg_size_pretty(pg_total_relation_size('"{schema}".inventory_daily_demand'))
                """
            )
        ).scalar()

        latest_runs = conn.execute(
            text(
                f"""
                SELECT run_id, status, sources_processed, rows_extracted, rows_loaded,
                       rows_dropped, db_size_mb, started_at, finished_at, error_message
                FROM "{schema}".etl_runs
                ORDER BY started_at DESC
                LIMIT 5
                """
            )
        ).mappings().all()

    total_rows = sum(int(r["row_count"]) for r in per_source_rows)
    return {
        "schema": schema,
        "table": f"{schema}.inventory_daily_demand",
        "table_total_size": table_size,
        "db_size_mb": get_database_size_mb(engine),
        "total_rows": total_rows,
        "per_source": [
            {
                "source_dataset": r["source_dataset"],
                "row_count": int(r["row_count"]),
                "unique_skus": int(r["unique_skus"]),
                "unique_warehouses": int(r["unique_warehouses"]),
                "min_date": str(r["min_date"]),
                "max_date": str(r["max_date"]),
                "negative_rows": int(r["negative_rows"]),
            }
            for r in per_source_rows
        ],
        "recent_runs": [
            {
                "run_id": r["run_id"],
                "status": r["status"],
                "sources_processed": list(r["sources_processed"] or []),
                "rows_extracted": int(r["rows_extracted"]),
                "rows_loaded": int(r["rows_loaded"]),
                "rows_dropped": int(r["rows_dropped"]),
                "db_size_mb": r["db_size_mb"],
                "started_at": str(r["started_at"]),
                "finished_at": str(r["finished_at"]) if r["finished_at"] else None,
                "error_message": r["error_message"],
            }
            for r in latest_runs
        ],
    }
