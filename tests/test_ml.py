"""Unit tests for Phase 3 ML feature engineering, LightGBM vs XGBoost training, flexible forecasting, and risk alerts."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.ml.features import FEATURE_COLUMNS, build_feature_table, build_next_step_feature_vector
from app.ml.forecaster import batch_forecast_all_series, forecast_series, load_model_bundle
from app.ml.risk import assess_inventory_risk
from app.ml.trainer import compute_regression_metrics, train_and_compare_models


def _make_synthetic_demand_df(n_days: int = 90) -> pd.DataFrame:
    """Create deterministic multi-SKU, multi-warehouse seasonal demand history."""
    rng = np.random.default_rng(42)
    start = date(2024, 1, 1)
    rows = []
    series_specs = [
        ("demand_forecasting", "S001", "P0001", "Electronics", 50.0, 200.0),
        ("m5", "CA_1", "FOODS_1_001", "FOODS", 12.0, 80.0),
        ("favorita", "FAV_STORE_1", "FAV_103665", "GROCERY", 25.0, 1200.0),
    ]
    for src, wh, sku, cat, base, closing in series_specs:
        for i in range(n_days):
            d = start + timedelta(days=i)
            seasonal = 1.0 + 0.25 * np.sin(2.0 * np.pi * d.weekday() / 7.0)
            outbound = max(0.0, round(base * seasonal + rng.normal(0, base * 0.08), 2))
            rows.append(
                {
                    "date": d,
                    "sku_id": sku,
                    "warehouse_id": wh,
                    "inbound_qty": round(base, 2),
                    "outbound_qty": outbound,
                    "closing_stock": closing,
                    "source_dataset": src,
                    "category": cat,
                    "is_promotion": bool(d.weekday() == 5),
                }
            )
    return pd.DataFrame(rows)


def test_build_feature_table_has_zero_leakage_and_matches_single_step_vector() -> None:
    df = _make_synthetic_demand_df(n_days=60)
    feat_df, enc = build_feature_table(df, drop_na_lags=True)

    assert not feat_df.empty
    for col in FEATURE_COLUMNS:
        assert col in feat_df.columns
        assert feat_df[col].notna().all()

    # Check lag_1 and rolling_mean_7 for a specific series on its last row
    sub = df[(df["sku_id"] == "P0001") & (df["warehouse_id"] == "S001")].sort_values("date")
    last_date = sub["date"].iloc[-1]
    history_before_last = sub["outbound_qty"].iloc[:-1].tolist()
    meta = enc.encode_meta("demand_forecasting", "S001", "P0001", "Electronics")

    vec = build_next_step_feature_vector(
        history_outbound=history_before_last,
        target_date=last_date,
        meta_codes=meta,
        is_promotion=bool(sub["is_promotion"].iloc[-1]),
    )
    row = feat_df[(feat_df["sku_id"] == "P0001") & (feat_df["date"] == pd.Timestamp(last_date))].iloc[0]
    expected_vec = row[list(FEATURE_COLUMNS)].to_numpy(dtype=float)

    np.testing.assert_allclose(vec.ravel(), expected_vec, rtol=1e-5, atol=1e-5)


def test_compute_regression_metrics() -> None:
    y_true = np.array([10.0, 20.0, 0.0, 30.0])
    y_pred = np.array([12.0, 18.0, 1.0, 27.0])
    metrics = compute_regression_metrics(y_true, y_pred)

    assert metrics["mae"] == pytest.approx(2.0)
    assert metrics["rmse"] == pytest.approx(np.sqrt((4 + 4 + 1 + 9) / 4), rel=1e-4)
    assert metrics["mape"] > 0
    assert metrics["wmape"] == pytest.approx((8.0 / 60.0) * 100.0, rel=1e-4)


def test_train_compare_and_flexible_horizon_forecasting(tmp_path: Path) -> None:
    df = _make_synthetic_demand_df(n_days=90)
    summary = train_and_compare_models(
        df=df,
        artifacts_dir=tmp_path,
        val_days=14,
        n_estimators=25,
        engine=None,
    )

    assert summary["status"] == "SUCCESS"
    assert summary["champion_model"] in {"lightgbm", "xgboost"}
    assert set(summary["models"].keys()) == {"lightgbm", "xgboost"}
    assert (tmp_path / "champion_bundle.joblib").is_file()
    assert (tmp_path / "lightgbm_bundle.joblib").is_file()
    assert (tmp_path / "xgboost_bundle.joblib").is_file()
    assert (tmp_path / "metrics.json").is_file()

    for m_name in ("lightgbm", "xgboost"):
        m = summary["models"][m_name]["metrics"]
        assert m["mae"] >= 0
        assert m["rmse"] >= 0
        assert m["mape"] >= 0

    bundle = load_model_bundle(tmp_path, model_name="champion")

    # Verify FLEXIBLE horizon_days: 7 days, 14 days, 45 days (NOT hardcoded to 30!)
    for horizon in (7, 14, 45):
        fc = forecast_series(
            bundle=bundle,
            series_df=df,
            sku_id="P0001",
            warehouse_id="S001",
            horizon_days=horizon,
            lead_time_days=7,
        )
        assert fc["horizon_days"] == horizon
        assert len(fc["daily_forecasts"]) == horizon
        assert all(d["predicted_outbound"] >= 0 for d in fc["daily_forecasts"])
        assert fc["daily_forecasts"][0]["horizon_day"] == 1
        assert fc["daily_forecasts"][-1]["horizon_day"] == horizon
        assert fc["risk_assessment"]["risk_level"] in {
            "CRITICAL_STOCKOUT",
            "UNDERSTOCK",
            "HEALTHY",
            "OVERSTOCK",
        }

    # Invalid horizon must raise ValueError
    with pytest.raises(ValueError, match="horizon_days"):
        forecast_series(
            bundle=bundle,
            series_df=df,
            sku_id="P0001",
            warehouse_id="S001",
            horizon_days=0,
        )


def test_assess_inventory_risk_all_four_states() -> None:
    # 1. CRITICAL_STOCKOUT: stock only covers 3 days < lead_time 7 days
    crit = assess_inventory_risk(
        sku_id="SKU-A",
        warehouse_id="WH-1",
        source_dataset="demand_forecasting",
        current_stock=30.0,
        forecast_daily_values=[10.0] * 14,
        historical_demand_std=2.0,
        lead_time_days=7,
    )
    assert crit.risk_level == "CRITICAL_STOCKOUT"
    assert crit.days_of_supply == pytest.approx(3.0)
    assert crit.recommended_order_qty > 0

    # 2. UNDERSTOCK: stock covers 10 days (> lead_time 7), but below 14-day demand + safety stock
    under = assess_inventory_risk(
        sku_id="SKU-B",
        warehouse_id="WH-1",
        source_dataset="demand_forecasting",
        current_stock=100.0,
        forecast_daily_values=[10.0] * 14,
        historical_demand_std=3.0,
        lead_time_days=7,
    )
    assert under.risk_level == "UNDERSTOCK"
    assert under.recommended_order_qty > 0

    # 3. HEALTHY: stock covers ~25 days (comfortably above 14-day + safety, below 60-day overstock)
    healthy = assess_inventory_risk(
        sku_id="SKU-C",
        warehouse_id="WH-1",
        source_dataset="demand_forecasting",
        current_stock=250.0,
        forecast_daily_values=[10.0] * 14,
        historical_demand_std=2.0,
        lead_time_days=7,
    )
    assert healthy.risk_level == "HEALTHY"
    assert healthy.recommended_order_qty == 0.0

    # 4. OVERSTOCK: stock covers 90 days (> 60-day overstock threshold)
    over = assess_inventory_risk(
        sku_id="SKU-D",
        warehouse_id="WH-1",
        source_dataset="demand_forecasting",
        current_stock=900.0,
        forecast_daily_values=[10.0] * 14,
        historical_demand_std=2.0,
        lead_time_days=7,
    )
    assert over.risk_level == "OVERSTOCK"
    assert over.days_of_supply == pytest.approx(90.0)
    assert over.recommended_order_qty == 0.0


def test_batch_forecast_matches_single_series_forecast(tmp_path: Path) -> None:
    df = _make_synthetic_demand_df(n_days=75)
    train_and_compare_models(df=df, artifacts_dir=tmp_path, val_days=14, n_estimators=20, engine=None)
    bundle = load_model_bundle(tmp_path, model_name="champion")

    single = forecast_series(
        bundle=bundle,
        series_df=df,
        sku_id="P0001",
        warehouse_id="S001",
        horizon_days=10,
        lead_time_days=7,
    )
    forecast_rows, alert_rows, risk_counts = batch_forecast_all_series(
        bundle=bundle,
        recent_df=df,
        horizon_days=10,
        lead_time_days=7,
    )

    assert len(alert_rows) == 3
    assert sum(risk_counts.values()) == 3
    p1_rows = [r for r in forecast_rows if r[1] == "P0001" and r[2] == "S001"]
    assert len(p1_rows) == 10
    batch_preds = [r[7] for r in p1_rows]
    single_preds = [d["predicted_outbound"] for d in single["daily_forecasts"]]
    np.testing.assert_allclose(batch_preds, single_preds, rtol=1e-5, atol=1e-5)
