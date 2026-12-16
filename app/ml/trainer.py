"""Training and evaluation pipeline comparing LightGBM and XGBoost for WMS demand forecasting."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sqlalchemy import text
from sqlalchemy.engine import Engine
from xgboost import XGBRegressor

from app.config import Settings, get_settings
from app.db import create_db_engine
from app.ml.features import FEATURE_COLUMNS, FeatureEncoder, build_feature_table
from app.ml.schema import init_ml_model_schema


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute MAE, RMSE, MAPE (on positive actuals), and wMAPE."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.maximum(np.asarray(y_pred, dtype=float), 0.0)
    abs_err = np.abs(yt - yp)

    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean((yt - yp) ** 2)))

    pos_mask = yt > 0
    if np.any(pos_mask):
        mape = float(np.mean(abs_err[pos_mask] / yt[pos_mask]) * 100.0)
    else:
        mape = 0.0

    denom = float(np.sum(np.abs(yt)))
    wmape = float((np.sum(abs_err) / denom) * 100.0) if denom > 0 else 0.0

    return {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "mape": round(mape, 4),
        "wmape": round(wmape, 4),
    }


def split_chronological_by_series(
    feat_df: pd.DataFrame,
    val_days: int = 28,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hold out the last `val_days` dates per (source_dataset, warehouse_id, sku_id) series."""
    work = feat_df.copy()
    work["_max_date"] = work.groupby(["source_dataset", "warehouse_id", "sku_id"])["date"].transform("max")
    cutoff = work["_max_date"] - pd.to_timedelta(val_days, unit="D")
    is_val = work["date"] > cutoff

    train_df = work.loc[~is_val].drop(columns=["_max_date"]).reset_index(drop=True)
    val_df = work.loc[is_val].drop(columns=["_max_date"]).reset_index(drop=True)

    if train_df.empty or val_df.empty:
        raise ValueError(
            f"Chronological split produced empty partition (train={len(train_df)}, val={len(val_df)}). "
            "Provide longer time-series history or smaller val_days."
        )
    return train_df, val_df


def load_training_data_from_db(engine: Engine, schema: str = "wms_ml") -> pd.DataFrame:
    """Load normalized daily demand data from wms_ml.inventory_daily_demand."""
    query = text(
        f"""
        SELECT date, sku_id, warehouse_id, inbound_qty, outbound_qty,
               closing_stock, source_dataset, category, is_promotion
        FROM "{schema}".inventory_daily_demand
        ORDER BY source_dataset, warehouse_id, sku_id, date
        """
    )
    with engine.connect() as conn:
        df = pd.read_sql(query, conn)
    return df


def train_and_compare_models(
    df: pd.DataFrame,
    artifacts_dir: Path,
    val_days: int = 28,
    n_estimators: int = 300,
    random_state: int = 42,
    engine: Engine | None = None,
    schema: str = "wms_ml",
) -> dict[str, Any]:
    """Train LightGBM and XGBoost on the exact same leak-free features, compare metrics, and save artifacts."""
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    feat_df, encoder = build_feature_table(df, drop_na_lags=True)
    train_df, val_df = split_chronological_by_series(feat_df, val_days=val_days)

    feature_cols = list(FEATURE_COLUMNS)
    X_train = train_df[feature_cols].to_numpy(dtype=float)
    y_train = train_df["outbound_qty"].to_numpy(dtype=float)
    X_val = val_df[feature_cols].to_numpy(dtype=float)
    y_val = val_df["outbound_qty"].to_numpy(dtype=float)

    train_start = pd.to_datetime(train_df["date"]).min().date()
    train_end = pd.to_datetime(train_df["date"]).max().date()
    val_start = pd.to_datetime(val_df["date"]).min().date()
    val_end = pd.to_datetime(val_df["date"]).max().date()

    run_stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    lgbm_params = {
        "n_estimators": n_estimators,
        "learning_rate": 0.05,
        "num_leaves": 63,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "min_child_samples": 20,
        "random_state": random_state,
        "n_jobs": -1,
        "verbosity": -1,
    }
    xgb_params = {
        "n_estimators": n_estimators,
        "learning_rate": 0.05,
        "max_depth": 7,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "min_child_weight": 5,
        "tree_method": "hist",
        "objective": "reg:squarederror",
        "random_state": random_state,
        "n_jobs": -1,
        "verbosity": 0,
    }

    candidates = [
        ("lightgbm", LGBMRegressor(**lgbm_params), lgbm_params),
        ("xgboost", XGBRegressor(**xgb_params), xgb_params),
    ]

    results: dict[str, dict[str, Any]] = {}
    trained_models: dict[str, Any] = {}

    for model_name, estimator, params in candidates:
        run_id = f"{model_name}-{run_stamp}-{uuid.uuid4().hex[:6]}"
        estimator.fit(X_train, y_train)
        val_pred = np.maximum(estimator.predict(X_val), 0.0)
        metrics = compute_regression_metrics(y_val, val_pred)

        # Also evaluate per source_dataset for transparency
        per_source_metrics: dict[str, dict[str, float]] = {}
        val_eval = val_df[["source_dataset", "outbound_qty"]].copy()
        val_eval["pred"] = val_pred
        for src, grp in val_eval.groupby("source_dataset"):
            per_source_metrics[str(src)] = compute_regression_metrics(
                grp["outbound_qty"].to_numpy(), grp["pred"].to_numpy()
            )

        artifact_path = artifacts_dir / f"{model_name}_bundle.joblib"
        bundle = {
            "run_id": run_id,
            "model_name": model_name,
            "model": estimator,
            "encoder": encoder,
            "feature_columns": feature_cols,
            "metrics": metrics,
            "per_source_metrics": per_source_metrics,
            "params": params,
            "trained_at": datetime.now(timezone.utc).isoformat(),
            "training_start": str(train_start),
            "training_end": str(train_end),
            "validation_start": str(val_start),
            "validation_end": str(val_end),
            "train_rows": int(len(train_df)),
            "val_rows": int(len(val_df)),
        }
        joblib.dump(bundle, artifact_path, compress=3)

        trained_models[model_name] = bundle
        results[model_name] = {
            "run_id": run_id,
            "model_name": model_name,
            "metrics": metrics,
            "per_source_metrics": per_source_metrics,
            "artifact_path": str(artifact_path),
            "params": params,
        }

    # Select champion by lowest RMSE (tie-break by MAE)
    champion_name = min(
        results.keys(),
        key=lambda m: (results[m]["metrics"]["rmse"], results[m]["metrics"]["mae"]),
    )
    champion_bundle = trained_models[champion_name]
    champion_path = artifacts_dir / "champion_bundle.joblib"
    joblib.dump(champion_bundle, champion_path, compress=3)

    summary = {
        "status": "SUCCESS",
        "champion_model": champion_name,
        "champion_run_id": results[champion_name]["run_id"],
        "champion_artifact": str(champion_path),
        "train_rows": int(len(train_df)),
        "val_rows": int(len(val_df)),
        "val_days": val_days,
        "training_period": [str(train_start), str(train_end)],
        "validation_period": [str(val_start), str(val_end)],
        "feature_count": len(feature_cols),
        "models": results,
    }

    metrics_file = artifacts_dir / "metrics.json"
    metrics_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Persist model run records into Supabase wms_ml.model_runs
    if engine is not None:
        init_ml_model_schema(engine, schema=schema)
        with engine.begin() as conn:
            # Clear previous champion flags so only latest champion is marked TRUE
            conn.execute(text(f'UPDATE "{schema}".model_runs SET is_champion = FALSE'))
            for model_name, info in results.items():
                is_champ = model_name == champion_name
                m = info["metrics"]
                conn.execute(
                    text(
                        f"""
                        INSERT INTO "{schema}".model_runs (
                            run_id, model_name, is_champion,
                            training_start, training_end, validation_start, validation_end,
                            train_rows, val_rows, mae, rmse, mape, wmape,
                            feature_columns, params_json, artifact_path, status
                        ) VALUES (
                            :run_id, :model_name, :is_champion,
                            :training_start, :training_end, :validation_start, :validation_end,
                            :train_rows, :val_rows, :mae, :rmse, :mape, :wmape,
                            CAST(:feature_columns AS jsonb), CAST(:params_json AS jsonb),
                            :artifact_path, 'SUCCESS'
                        )
                        """
                    ),
                    {
                        "run_id": info["run_id"],
                        "model_name": model_name,
                        "is_champion": is_champ,
                        "training_start": train_start,
                        "training_end": train_end,
                        "validation_start": val_start,
                        "validation_end": val_end,
                        "train_rows": int(len(train_df)),
                        "val_rows": int(len(val_df)),
                        "mae": m["mae"],
                        "rmse": m["rmse"],
                        "mape": m["mape"],
                        "wmape": m["wmape"],
                        "feature_columns": json.dumps(feature_cols),
                        "params_json": json.dumps(info["params"]),
                        "artifact_path": info["artifact_path"],
                    },
                )

    return summary


def run_training_from_db(
    settings: Settings | None = None,
    val_days: int = 28,
    n_estimators: int = 300,
) -> dict[str, Any]:
    """Load data from Supabase wms_ml, train LightGBM + XGBoost, save artifacts, and log runs."""
    cfg = settings or get_settings()
    engine = create_db_engine(cfg)
    try:
        df = load_training_data_from_db(engine, schema=cfg.ml_schema)
        return train_and_compare_models(
            df=df,
            artifacts_dir=cfg.artifacts_dir,
            val_days=val_days,
            n_estimators=n_estimators,
            engine=engine,
            schema=cfg.ml_schema,
        )
    finally:
        engine.dispose()
