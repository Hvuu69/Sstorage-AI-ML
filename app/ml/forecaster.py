"""Flexible-horizon recursive demand forecaster and batch risk evaluator."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from psycopg2.extras import execute_values
from sqlalchemy import text
from sqlalchemy.engine import Engine

from app.ml.features import build_next_step_feature_vector
from app.ml.risk import InventoryRiskAssessment, assess_inventory_risk
from app.ml.schema import init_ml_model_schema

MIN_HORIZON_DAYS = 1
MAX_HORIZON_DAYS = 365

_BUNDLE_CACHE: dict[str, tuple[int, dict[str, Any]]] = {}


def load_model_bundle(artifacts_dir: Path, model_name: str | None = None) -> dict[str, Any]:
    """Load champion model bundle (or 'lightgbm'/'xgboost') with mtime-checked in-memory cache."""
    if model_name is None or model_name == "champion":
        path = artifacts_dir / "champion_bundle.joblib"
    else:
        path = artifacts_dir / f"{model_name}_bundle.joblib"
    if not path.is_file():
        raise FileNotFoundError(
            f"Model artifact not found at {path}. Run model training first."
        )
    key = str(path.resolve())
    mtime_ns = path.stat().st_mtime_ns
    cached = _BUNDLE_CACHE.get(key)
    if cached and cached[0] == mtime_ns:
        return cached[1]
    bundle = joblib.load(path)
    _BUNDLE_CACHE[key] = (mtime_ns, bundle)
    return bundle


def forecast_series(
    *,
    bundle: dict[str, Any],
    series_df: pd.DataFrame,
    sku_id: str,
    warehouse_id: str,
    horizon_days: int,
    source_dataset: str | None = None,
    lead_time_days: int = 7,
    service_level_z: float = 1.65,
    overstock_dos_threshold: float = 60.0,
    current_stock_override: float | None = None,
    policy_max_stock: float | None = None,
    policy_min_stock: float | None = None,
    policy_safety_stock: float | None = None,
    history_tail_days: int = 30,
) -> dict[str, Any]:
    """Recursively forecast outbound demand for ANY flexible `horizon_days` (1..365) and evaluate inventory risk."""
    if not isinstance(horizon_days, int) or not (MIN_HORIZON_DAYS <= horizon_days <= MAX_HORIZON_DAYS):
        raise ValueError(
            f"horizon_days must be an integer between {MIN_HORIZON_DAYS} and {MAX_HORIZON_DAYS}, got {horizon_days!r}"
        )

    sub = series_df[
        (series_df["sku_id"] == sku_id) & (series_df["warehouse_id"] == warehouse_id)
    ].copy()
    if source_dataset:
        sub = sub[sub["source_dataset"] == source_dataset]
    if sub.empty:
        raise ValueError(
            f"No historical demand data found for sku_id='{sku_id}', warehouse_id='{warehouse_id}'."
        )

    sub["date"] = pd.to_datetime(sub["date"]).dt.date
    sub = sub.sort_values("date").reset_index(drop=True)

    resolved_source = str(sub["source_dataset"].iloc[-1])
    category = sub["category"].iloc[-1] if "category" in sub.columns and pd.notna(sub["category"].iloc[-1]) else None
    last_date: date = sub["date"].iloc[-1]
    current_stock = (
        float(current_stock_override)
        if current_stock_override is not None
        else float(sub["closing_stock"].iloc[-1])
    )

    history_outbound = [max(float(v), 0.0) for v in sub["outbound_qty"].tolist()]
    recent_28 = history_outbound[-28:]
    hist_std = float(np.std(recent_28, ddof=1)) if len(recent_28) > 1 else 0.0

    encoder = bundle["encoder"]
    model = bundle["model"]
    meta_codes = encoder.encode_meta(
        source_dataset=resolved_source,
        warehouse_id=warehouse_id,
        sku_id=sku_id,
        category=category,
    )

    daily_forecasts: list[dict[str, Any]] = []
    pred_values: list[float] = []
    rolling_buffer = list(history_outbound[-60:])  # keep sufficient rolling context

    for step in range(1, horizon_days + 1):
        target_date = last_date + timedelta(days=step)
        x_row = build_next_step_feature_vector(
            history_outbound=rolling_buffer,
            target_date=target_date,
            meta_codes=meta_codes,
            is_promotion=False,
        )
        raw_pred = float(model.predict(x_row)[0])
        pred = round(max(raw_pred, 0.0), 2)
        pred_values.append(pred)
        rolling_buffer.append(pred)
        daily_forecasts.append(
            {
                "date": target_date.isoformat(),
                "horizon_day": step,
                "predicted_outbound": pred,
            }
        )

    risk: InventoryRiskAssessment = assess_inventory_risk(
        sku_id=sku_id,
        warehouse_id=warehouse_id,
        source_dataset=resolved_source,
        current_stock=current_stock,
        forecast_daily_values=pred_values,
        historical_demand_std=hist_std,
        lead_time_days=lead_time_days,
        service_level_z=service_level_z,
        overstock_dos_threshold=overstock_dos_threshold,
        policy_max_stock=policy_max_stock,
        policy_min_stock=policy_min_stock,
        policy_safety_stock=policy_safety_stock,
    )

    tail = sub.tail(history_tail_days)
    recent_history = [
        {
            "date": row["date"].isoformat(),
            "inbound_qty": round(float(row["inbound_qty"]), 2),
            "outbound_qty": round(float(row["outbound_qty"]), 2),
            "closing_stock": round(float(row["closing_stock"]), 2),
        }
        for _, row in tail.iterrows()
    ]

    return {
        "sku_id": sku_id,
        "warehouse_id": warehouse_id,
        "source_dataset": resolved_source,
        "category": category,
        "model_name": bundle["model_name"],
        "model_run_id": bundle["run_id"],
        "horizon_days": horizon_days,
        "last_history_date": last_date.isoformat(),
        "current_stock": round(current_stock, 2),
        "total_predicted_demand": round(float(sum(pred_values)), 2),
        "avg_daily_demand": round(float(sum(pred_values) / horizon_days), 2),
        "peak_daily_demand": round(float(max(pred_values)), 2),
        "daily_forecasts": daily_forecasts,
        "recent_history": recent_history,
        "risk_assessment": risk.to_dict(),
    }


def load_live_policies_map(engine: Engine) -> dict[str, dict[str, Any]]:
    """Read-only lookup of live operational policies & balances from public tables keyed by SKU."""
    try:
        with engine.connect() as conn:
            rows = conn.execute(
                text(
                    """
                    SELECT p.sku,
                           COALESCE(ib.quantity_on_hand, 0) AS quantity_on_hand,
                           ip.minimum_quantity,
                           ip.maximum_quantity,
                           ip.safety_stock,
                           ip.lead_time_days
                    FROM public.products p
                    LEFT JOIN public.inventory_balances ib ON ib.product_id = p.id
                    LEFT JOIN public.inventory_policies ip ON ip.product_id = p.id
                    """
                )
            ).mappings().all()
        return {
            str(r["sku"]): {
                "quantity_on_hand": float(r["quantity_on_hand"]),
                "minimum_quantity": float(r["minimum_quantity"]) if r["minimum_quantity"] is not None else None,
                "maximum_quantity": float(r["maximum_quantity"]) if r["maximum_quantity"] is not None else None,
                "safety_stock": float(r["safety_stock"]) if r["safety_stock"] is not None else None,
                "lead_time_days": int(r["lead_time_days"]) if r["lead_time_days"] is not None else None,
            }
            for r in rows
        }
    except Exception:
        return {}


def batch_forecast_all_series(
    *,
    bundle: dict[str, Any],
    recent_df: pd.DataFrame,
    horizon_days: int = 14,
    lead_time_days: int = 7,
    service_level_z: float = 1.65,
    overstock_dos_threshold: float = 60.0,
    live_policies_map: dict[str, dict[str, Any]] | None = None,
) -> tuple[list[tuple], list[tuple], dict[str, int]]:
    """Vectorized multi-step recursive forecasting across all series (only `horizon_days` model.predict calls)."""
    if not isinstance(horizon_days, int) or not (MIN_HORIZON_DAYS <= horizon_days <= MAX_HORIZON_DAYS):
        raise ValueError(
            f"horizon_days must be an integer between {MIN_HORIZON_DAYS} and {MAX_HORIZON_DAYS}, got {horizon_days!r}"
        )

    encoder = bundle["encoder"]
    model = bundle["model"]
    run_id = bundle["run_id"]
    model_name = bundle["model_name"]

    series_states: list[dict[str, Any]] = []
    for (src, wh, sku), grp in recent_df.groupby(
        ["source_dataset", "warehouse_id", "sku_id"], sort=True
    ):
        g = grp.copy()
        g["date"] = pd.to_datetime(g["date"]).dt.date
        g = g.sort_values("date")
        outbound_hist = [max(float(v), 0.0) for v in g["outbound_qty"].tolist()]
        recent_28 = outbound_hist[-28:]
        hist_std = float(np.std(recent_28, ddof=1)) if len(recent_28) > 1 else 0.0
        cat = g["category"].iloc[-1] if "category" in g.columns and pd.notna(g["category"].iloc[-1]) else None
        series_states.append(
            {
                "src": str(src),
                "wh": str(wh),
                "sku": str(sku),
                "last_date": g["date"].iloc[-1],
                "current_stock": float(g["closing_stock"].iloc[-1]),
                "hist_std": hist_std,
                "meta_codes": encoder.encode_meta(str(src), str(wh), str(sku), cat),
                "buffer": list(outbound_hist[-60:]),
                "preds": [],
                "dates": [],
            }
        )

    if not series_states:
        return [], [], {}

    # Vectorized step-by-step prediction across all series
    for step in range(1, horizon_days + 1):
        x_rows = []
        for st in series_states:
            t_date = st["last_date"] + timedelta(days=step)
            st["dates"].append(t_date)
            x_rows.append(
                build_next_step_feature_vector(
                    history_outbound=st["buffer"],
                    target_date=t_date,
                    meta_codes=st["meta_codes"],
                    is_promotion=False,
                )[0]
            )
        x_batch = np.asarray(x_rows, dtype=float)
        step_preds = np.maximum(model.predict(x_batch), 0.0)
        for st, val in zip(series_states, step_preds):
            p = round(float(val), 2)
            st["preds"].append(p)
            st["buffer"].append(p)

    forecast_rows = []
    alert_rows = []
    risk_counts: dict[str, int] = {
        "CRITICAL_STOCKOUT": 0,
        "UNDERSTOCK": 0,
        "HEALTHY": 0,
        "OVERSTOCK": 0,
    }

    policies = live_policies_map or {}
    for st in series_states:
        pol = policies.get(st["sku"]) if st["src"] == "wms_live" else None
        effective_stock = pol["quantity_on_hand"] if pol else st["current_stock"]
        effective_lead = (
            pol["lead_time_days"]
            if pol and pol.get("lead_time_days") is not None
            else lead_time_days
        )
        ra = assess_inventory_risk(
            sku_id=st["sku"],
            warehouse_id=st["wh"],
            source_dataset=st["src"],
            current_stock=effective_stock,
            forecast_daily_values=st["preds"],
            historical_demand_std=st["hist_std"],
            lead_time_days=effective_lead,
            service_level_z=service_level_z,
            overstock_dos_threshold=overstock_dos_threshold,
            policy_max_stock=pol.get("maximum_quantity") if pol else None,
            policy_min_stock=pol.get("minimum_quantity") if pol else None,
            policy_safety_stock=pol.get("safety_stock") if pol else None,
        ).to_dict()
        risk_counts[ra["risk_level"]] = risk_counts.get(ra["risk_level"], 0) + 1

        for step_idx, (f_date, p_val) in enumerate(zip(st["dates"], st["preds"]), start=1):
            forecast_rows.append(
                (
                    run_id,
                    st["sku"],
                    st["wh"],
                    st["src"],
                    f_date.isoformat(),
                    step_idx,
                    horizon_days,
                    p_val,
                    model_name,
                )
            )

        alert_rows.append(
            (
                run_id,
                st["sku"],
                st["wh"],
                st["src"],
                horizon_days,
                ra["current_stock"],
                ra["avg_daily_forecast"],
                ra["total_forecast_demand"],
                ra["demand_std"],
                ra["lead_time_days"],
                ra["safety_stock"],
                ra["reorder_point"],
                ra["days_of_supply"],
                ra["risk_level"],
                ra["recommended_order_qty"],
                ra["message"],
            )
        )

    return forecast_rows, alert_rows, risk_counts


def evaluate_all_series_and_persist(
    engine: Engine,
    bundle: dict[str, Any],
    horizon_days: int = 14,
    lead_time_days: int = 7,
    schema: str = "wms_ml",
) -> dict[str, Any]:
    """Forecast all (source, warehouse, sku) series in wms_ml and persist forecasts + risk alerts to Supabase."""
    init_ml_model_schema(engine, schema=schema)

    # Fetch last 60 days per series (sufficient for lag-28 + rolling-28)
    query = text(
        f"""
        WITH ranked AS (
            SELECT date, sku_id, warehouse_id, inbound_qty, outbound_qty,
                   closing_stock, source_dataset, category,
                   ROW_NUMBER() OVER (
                       PARTITION BY source_dataset, warehouse_id, sku_id
                       ORDER BY date DESC
                   ) AS rn
            FROM "{schema}".inventory_daily_demand
        )
        SELECT date, sku_id, warehouse_id, inbound_qty, outbound_qty,
               closing_stock, source_dataset, category
        FROM ranked
        WHERE rn <= 60
        ORDER BY source_dataset, warehouse_id, sku_id, date
        """
    )
    with engine.connect() as conn:
        recent_df = pd.read_sql(query, conn)

    if recent_df.empty:
        return {"evaluated_series": 0, "risk_counts": {}, "horizon_days": horizon_days}

    run_id = bundle["run_id"]
    model_name = bundle["model_name"]
    live_policies = load_live_policies_map(engine)
    forecast_rows, alert_rows, risk_counts = batch_forecast_all_series(
        bundle=bundle,
        recent_df=recent_df,
        horizon_days=horizon_days,
        lead_time_days=lead_time_days,
        live_policies_map=live_policies,
    )

    raw_conn = engine.raw_connection()
    try:
        with raw_conn.cursor() as cur:
            execute_values(
                cur,
                f"""
                INSERT INTO "{schema}".demand_forecasts (
                    run_id, sku_id, warehouse_id, source_dataset,
                    forecast_date, horizon_day, horizon_days,
                    predicted_outbound, model_name
                ) VALUES %s
                ON CONFLICT (run_id, source_dataset, warehouse_id, sku_id, forecast_date)
                DO UPDATE SET
                    horizon_day = EXCLUDED.horizon_day,
                    horizon_days = EXCLUDED.horizon_days,
                    predicted_outbound = EXCLUDED.predicted_outbound,
                    model_name = EXCLUDED.model_name,
                    generated_at = NOW()
                """,
                forecast_rows,
                page_size=2000,
            )
            execute_values(
                cur,
                f"""
                INSERT INTO "{schema}".inventory_risk_alerts (
                    run_id, sku_id, warehouse_id, source_dataset, horizon_days,
                    current_stock, avg_daily_forecast, total_forecast_demand,
                    demand_std, lead_time_days, safety_stock, reorder_point,
                    days_of_supply, risk_level, recommended_order_qty, message
                ) VALUES %s
                ON CONFLICT (run_id, source_dataset, warehouse_id, sku_id, horizon_days)
                DO UPDATE SET
                    current_stock = EXCLUDED.current_stock,
                    avg_daily_forecast = EXCLUDED.avg_daily_forecast,
                    total_forecast_demand = EXCLUDED.total_forecast_demand,
                    demand_std = EXCLUDED.demand_std,
                    lead_time_days = EXCLUDED.lead_time_days,
                    safety_stock = EXCLUDED.safety_stock,
                    reorder_point = EXCLUDED.reorder_point,
                    days_of_supply = EXCLUDED.days_of_supply,
                    risk_level = EXCLUDED.risk_level,
                    recommended_order_qty = EXCLUDED.recommended_order_qty,
                    message = EXCLUDED.message,
                    evaluated_at = NOW()
                """,
                alert_rows,
                page_size=1000,
            )
        raw_conn.commit()
    except Exception:
        raw_conn.rollback()
        raise
    finally:
        raw_conn.close()

    return {
        "run_id": run_id,
        "model_name": model_name,
        "horizon_days": horizon_days,
        "evaluated_series": len(alert_rows),
        "forecasts_persisted": len(forecast_rows),
        "risk_counts": risk_counts,
    }
