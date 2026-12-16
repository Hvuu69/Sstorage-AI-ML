"""CLI entrypoint to train LightGBM & XGBoost, evaluate flexible forecasts, and persist risk alerts."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import get_settings
from app.db import create_db_engine
from app.ml.forecaster import evaluate_all_series_and_persist, load_model_bundle
from app.ml.trainer import run_training_from_db


def main() -> None:
    parser = argparse.ArgumentParser(description="Train WMS demand forecasting models & evaluate risk.")
    parser.add_argument("--val-days", type=int, default=28, help="Validation window in days per series.")
    parser.add_argument("--n-estimators", type=int, default=300, help="Number of boosting rounds.")
    parser.add_argument("--horizon-days", type=int, default=14, help="Default risk-evaluation horizon (flexible).")
    parser.add_argument("--lead-time-days", type=int, default=7, help="Default replenishment lead time in days.")
    args = parser.parse_args()

    cfg = get_settings()
    train_summary = run_training_from_db(
        settings=cfg,
        val_days=args.val_days,
        n_estimators=args.n_estimators,
    )
    print("=== Model Training & Comparison ===")
    print(json.dumps(train_summary, indent=2))

    bundle = load_model_bundle(cfg.artifacts_dir, model_name="champion")
    engine = create_db_engine(cfg)
    try:
        risk_summary = evaluate_all_series_and_persist(
            engine=engine,
            bundle=bundle,
            horizon_days=args.horizon_days,
            lead_time_days=args.lead_time_days,
            schema=cfg.ml_schema,
        )
        print("\n=== Risk Alert Evaluation & Persistence ===")
        print(json.dumps(risk_summary, indent=2))
    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
