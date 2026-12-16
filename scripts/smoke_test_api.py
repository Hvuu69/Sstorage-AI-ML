"""Live end-to-end smoke test of FastAPI + WMS AI Chatbot against real Supabase DB & trained models."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient

from app.api.main import app


def main() -> None:
    with TestClient(app) as client:
        health = client.get("/api/ml/health").json()
        assert health["status"] == "ok", f"Health failed: {health}"
        assert health["champion_model_ready"] is True

        etl = client.get("/api/ml/etl/status").json()
        assert etl["db_status"]["total_rows"] >= 193895

        models = client.get("/api/ml/models").json()
        assert models["champion"]["model_name"] in {"xgboost", "lightgbm"}

        forecast = client.post(
            "/api/ml/forecast",
            json={"sku_id": "SW-BEP-001", "warehouse_id": "MAIN_WMS", "horizon_days": 21},
        ).json()
        assert forecast["horizon_days"] == 21
        assert len(forecast["daily_forecasts"]) == 21
        assert forecast["source_dataset"] == "wms_live"

        alerts_live = client.get(
            "/api/ml/risk-alerts", params={"source_dataset": "wms_live", "limit": 5}
        ).json()
        assert alerts_live["total"] == 123

        chat_in = client.post(
            "/api/ml/chat",
            json={"message": "Dự báo nhu cầu mã SW-BEP-001 trong 21 ngày tới?"},
        ).json()
        assert chat_in["in_scope"] is True
        assert chat_in["intent"] == "SKU_FORECAST"

        chat_out = client.post(
            "/api/ml/chat",
            json={"message": "Thời tiết TP.HCM ngày mai thế nào?"},
        ).json()
        assert chat_out["in_scope"] is False
        assert chat_out["intent"] == "OUT_OF_SCOPE"

        print(
            json.dumps(
                {
                    "health": health,
                    "etl_total_rows": etl["db_status"]["total_rows"],
                    "champion_model": models["champion"]["model_name"],
                    "forecast_sw_bep_001_21d": {
                        "product_name": forecast.get("product_name"),
                        "current_stock": forecast["current_stock"],
                        "total_predicted_demand": forecast["total_predicted_demand"],
                        "avg_daily_demand": forecast["avg_daily_demand"],
                        "risk_level": forecast["risk_assessment"]["risk_level"],
                        "days_of_supply": forecast["risk_assessment"]["days_of_supply"],
                        "safety_stock": forecast["risk_assessment"]["safety_stock"],
                        "lead_time_days": forecast["risk_assessment"]["lead_time_days"],
                        "recommended_order_qty": forecast["risk_assessment"]["recommended_order_qty"],
                    },
                    "wms_live_risk_summary": alerts_live["summary"],
                    "chat_sw_bep_001_preview": chat_in["reply"].splitlines()[:4],
                    "chat_out_of_scope_blocked": not chat_out["in_scope"],
                },
                indent=2,
                ensure_ascii=False,
            )
        )


if __name__ == "__main__":
    main()
