"""Database DDL for wms_ml model runs, demand forecasts, and inventory risk alerts."""

from __future__ import annotations

from sqlalchemy import text
from sqlalchemy.engine import Engine


def init_ml_model_schema(engine: Engine, schema: str = "wms_ml") -> None:
    """Create ML tracking, forecast, and risk alert tables inside wms_ml."""
    ddl_statements = [
        f'CREATE SCHEMA IF NOT EXISTS "{schema}"',
        f"""
        CREATE TABLE IF NOT EXISTS "{schema}".model_runs (
            run_id TEXT PRIMARY KEY,
            model_name TEXT NOT NULL,
            is_champion BOOLEAN NOT NULL DEFAULT FALSE,
            training_start DATE,
            training_end DATE,
            validation_start DATE,
            validation_end DATE,
            train_rows BIGINT NOT NULL DEFAULT 0,
            val_rows BIGINT NOT NULL DEFAULT 0,
            mae DOUBLE PRECISION,
            rmse DOUBLE PRECISION,
            mape DOUBLE PRECISION,
            wmape DOUBLE PRECISION,
            feature_columns JSONB NOT NULL DEFAULT '[]'::jsonb,
            params_json JSONB NOT NULL DEFAULT '{{}}'::jsonb,
            artifact_path TEXT,
            status TEXT NOT NULL CHECK (status IN ('RUNNING', 'SUCCESS', 'FAILED')),
            error_message TEXT,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        )
        """,
        f"""
        CREATE INDEX IF NOT EXISTS idx_model_runs_created
            ON "{schema}".model_runs (created_at DESC)
        """,
        f"""
        CREATE TABLE IF NOT EXISTS "{schema}".demand_forecasts (
            id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
            run_id TEXT NOT NULL,
            sku_id TEXT NOT NULL,
            warehouse_id TEXT NOT NULL,
            source_dataset TEXT NOT NULL,
            forecast_date DATE NOT NULL,
            horizon_day INT NOT NULL CHECK (horizon_day >= 1),
            horizon_days INT NOT NULL CHECK (horizon_days >= 1),
            predicted_outbound DOUBLE PRECISION NOT NULL CHECK (predicted_outbound >= 0),
            model_name TEXT NOT NULL,
            generated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            UNIQUE (run_id, source_dataset, warehouse_id, sku_id, forecast_date)
        )
        """,
        f"""
        CREATE INDEX IF NOT EXISTS idx_forecasts_sku_wh_date
            ON "{schema}".demand_forecasts (sku_id, warehouse_id, forecast_date)
        """,
        f"""
        CREATE TABLE IF NOT EXISTS "{schema}".inventory_risk_alerts (
            id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
            run_id TEXT NOT NULL,
            sku_id TEXT NOT NULL,
            warehouse_id TEXT NOT NULL,
            source_dataset TEXT NOT NULL,
            horizon_days INT NOT NULL CHECK (horizon_days >= 1),
            current_stock DOUBLE PRECISION NOT NULL CHECK (current_stock >= 0),
            avg_daily_forecast DOUBLE PRECISION NOT NULL CHECK (avg_daily_forecast >= 0),
            total_forecast_demand DOUBLE PRECISION NOT NULL CHECK (total_forecast_demand >= 0),
            demand_std DOUBLE PRECISION NOT NULL CHECK (demand_std >= 0),
            lead_time_days INT NOT NULL CHECK (lead_time_days >= 0),
            safety_stock DOUBLE PRECISION NOT NULL CHECK (safety_stock >= 0),
            reorder_point DOUBLE PRECISION NOT NULL CHECK (reorder_point >= 0),
            days_of_supply DOUBLE PRECISION,
            risk_level TEXT NOT NULL CHECK (
                risk_level IN ('CRITICAL_STOCKOUT', 'UNDERSTOCK', 'HEALTHY', 'OVERSTOCK')
            ),
            recommended_order_qty DOUBLE PRECISION NOT NULL CHECK (recommended_order_qty >= 0),
            message TEXT NOT NULL,
            evaluated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            UNIQUE (run_id, source_dataset, warehouse_id, sku_id, horizon_days)
        )
        """,
        f"""
        CREATE INDEX IF NOT EXISTS idx_risk_alerts_level_eval
            ON "{schema}".inventory_risk_alerts (risk_level, evaluated_at DESC)
        """,
        f"""
        CREATE INDEX IF NOT EXISTS idx_risk_alerts_sku_wh
            ON "{schema}".inventory_risk_alerts (sku_id, warehouse_id)
        """,
    ]

    with engine.begin() as conn:
        for stmt in ddl_statements:
            conn.execute(text(stmt))
