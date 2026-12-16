"""Pytest suite for Phase 4 FastAPI endpoints and Smart WMS scope-guarded AI chatbot."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.api.main import create_app
from app.chatbot.assistant import extract_entities, extract_is_random, extract_limit, normalize_text
from app.config import Settings
from app.ml.trainer import train_and_compare_models


def _make_mock_demand_df(n_days: int = 75) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    start = date(2024, 1, 1)
    rows = []
    specs = [
        ("demand_forecasting", "S001", "P0001", "Electronics", 40.0, 120.0),
        ("m5", "CA_1", "FOODS_1_001", "FOODS", 15.0, 45.0),
    ]
    for src, wh, sku, cat, base, stock in specs:
        for i in range(n_days):
            d = start + timedelta(days=i)
            out = max(0.0, round(base + rng.normal(0, base * 0.1), 2))
            rows.append(
                {
                    "date": d,
                    "sku_id": sku,
                    "warehouse_id": wh,
                    "inbound_qty": base,
                    "outbound_qty": out,
                    "closing_stock": stock,
                    "source_dataset": src,
                    "category": cat,
                    "is_promotion": False,
                }
            )
    return pd.DataFrame(rows)


class FakeWmsRepository:
    """In-memory repository stub for deterministic FastAPI + chatbot testing."""

    def __init__(self, df: pd.DataFrame, model_summary: dict[str, Any], artifacts_dir: Path | None = None):
        self.df = df
        self.model_summary = model_summary
        self.artifacts_dir = artifacts_dir
        self.engine = None

    def check_connection(self) -> bool:
        return True

    def get_catalog(self, source_dataset: str | None = None) -> dict[str, Any]:
        sub = self.df[self.df["source_dataset"] == source_dataset] if source_dataset else self.df
        return {
            "total_series": int(sub.groupby(["source_dataset", "warehouse_id", "sku_id"]).ngroups),
            "sources": sorted(sub["source_dataset"].unique().tolist()),
            "warehouses": sorted(sub["warehouse_id"].unique().tolist()),
            "skus": sorted(sub["sku_id"].unique().tolist()),
            "categories": sorted(sub["category"].dropna().unique().tolist()),
            "series": [
                {
                    "source_dataset": src,
                    "warehouse_id": wh,
                    "sku_id": sku,
                    "category": grp["category"].iloc[0],
                    "min_date": str(grp["date"].min()),
                    "max_date": str(grp["date"].max()),
                    "days_count": len(grp),
                }
                for (src, wh, sku), grp in sub.groupby(["source_dataset", "warehouse_id", "sku_id"])
            ],
        }

    def get_series_history(
        self,
        sku_id: str,
        warehouse_id: str,
        source_dataset: str | None = None,
        limit_days: int = 120,
    ) -> pd.DataFrame:
        sub = self.df[(self.df["sku_id"] == sku_id) & (self.df["warehouse_id"] == warehouse_id)]
        if source_dataset:
            sub = sub[sub["source_dataset"] == source_dataset]
        return sub.sort_values("date").tail(limit_days).reset_index(drop=True)

    def find_series_for_sku(self, sku_id: str) -> list[dict[str, Any]]:
        sub = self.df[self.df["sku_id"].str.lower() == sku_id.lower()]
        return [
            {
                "source_dataset": src,
                "warehouse_id": wh,
                "sku_id": sku,
                "category": grp["category"].iloc[0],
            }
            for (src, wh, sku), grp in sub.groupby(["source_dataset", "warehouse_id", "sku_id"])
        ]

    def get_model_runs(self, limit: int = 10) -> dict[str, Any]:
        champ_name = self.model_summary["champion_model"]
        runs = []
        for name, info in self.model_summary["models"].items():
            m = info["metrics"]
            runs.append(
                {
                    "run_id": info["run_id"],
                    "model_name": name,
                    "is_champion": name == champ_name,
                    "training_start": self.model_summary["training_period"][0],
                    "training_end": self.model_summary["training_period"][1],
                    "validation_start": self.model_summary["validation_period"][0],
                    "validation_end": self.model_summary["validation_period"][1],
                    "train_rows": self.model_summary["train_rows"],
                    "val_rows": self.model_summary["val_rows"],
                    "mae": m["mae"],
                    "rmse": m["rmse"],
                    "mape": m["mape"],
                    "wmape": m["wmape"],
                    "status": "SUCCESS",
                    "created_at": "2026-12-09T14:00:00Z",
                }
            )
        champ = next(r for r in runs if r["is_champion"])
        return {"champion": champ, "runs": runs[:limit], "comparison_summary": self.model_summary}

    def list_risk_alerts(
        self,
        risk_level: str | None = None,
        risk_levels: list[str] | None = None,
        warehouse_id: str | None = None,
        sku_id: str | None = None,
        source_dataset: str | None = None,
        horizon_days: int | None = None,
        min_recommended_order: float | None = None,
        min_avg_daily_forecast: float | None = None,
        sort_by: str = "risk",
        randomize: bool = False,
        distinct_sku: bool = False,
        limit: int = 50,
        offset: int = 0,
    ) -> dict[str, Any]:
        all_items = [
            {
                "sku_id": "P0001",
                "warehouse_id": "S001",
                "source_dataset": "demand_forecasting",
                "horizon_days": 14,
                "current_stock": 120.0,
                "avg_daily_forecast": 40.0,
                "total_forecast_demand": 560.0,
                "demand_std": 4.0,
                "lead_time_days": 7,
                "safety_stock": 17.5,
                "reorder_point": 297.5,
                "days_of_supply": 3.0,
                "risk_level": "CRITICAL_STOCKOUT",
                "recommended_order_qty": 458.0,
                "message": "Nguy cơ cạn hàng nghiêm trọng cho P0001 (S001).",
                "evaluated_at": "2026-12-09T14:00:00Z",
            },
            {
                "sku_id": "FOODS_1_001",
                "warehouse_id": "CA_1",
                "source_dataset": "m5",
                "horizon_days": 14,
                "current_stock": 45.0,
                "avg_daily_forecast": 15.0,
                "total_forecast_demand": 210.0,
                "demand_std": 2.0,
                "lead_time_days": 7,
                "safety_stock": 8.7,
                "reorder_point": 113.7,
                "days_of_supply": 3.0,
                "risk_level": "UNDERSTOCK",
                "recommended_order_qty": 174.0,
                "message": "Cảnh báo thiếu hàng cho FOODS_1_001 (CA_1).",
                "evaluated_at": "2026-12-09T14:00:00Z",
            },
        ]
        if risk_level == "OVERSTOCK":
            all_items.append(
                {
                    "sku_id": "OVR-001",
                    "warehouse_id": "MAIN_WMS",
                    "source_dataset": "wms_live",
                    "horizon_days": 14,
                    "current_stock": 550.0,
                    "avg_daily_forecast": 3.0,
                    "total_forecast_demand": 42.0,
                    "demand_std": 1.0,
                    "lead_time_days": 5,
                    "safety_stock": 20.0,
                    "reorder_point": 35.0,
                    "days_of_supply": 183.3,
                    "risk_level": "OVERSTOCK",
                    "recommended_order_qty": 0.0,
                    "message": "Tồn kho dư thừa cho OVR-001.",
                    "evaluated_at": "2026-12-09T14:00:00Z",
                }
            )
        filtered = []
        for it in all_items:
            if risk_level and it["risk_level"] != risk_level:
                continue
            if risk_levels:
                ok_lvl = it["risk_level"] in risk_levels
                ok_ord = min_recommended_order is not None and it["recommended_order_qty"] >= min_recommended_order
                if not (ok_lvl or ok_ord):
                    continue
            elif min_recommended_order is not None and it["recommended_order_qty"] < min_recommended_order:
                continue
            if min_avg_daily_forecast is not None and it["avg_daily_forecast"] < min_avg_daily_forecast:
                continue
            if warehouse_id and it["warehouse_id"] != warehouse_id:
                continue
            if sku_id and sku_id.lower() not in it["sku_id"].lower():
                continue
            if source_dataset and it["source_dataset"] != source_dataset:
                continue
            if horizon_days is not None and it["horizon_days"] != horizon_days:
                continue
            filtered.append(it)

        if sort_by == "demand_desc":
            filtered.sort(key=lambda x: x["total_forecast_demand"], reverse=True)
        elif sort_by == "order_desc":
            filtered.sort(key=lambda x: x["recommended_order_qty"], reverse=True)
        elif sort_by == "overstock_desc":
            filtered.sort(
                key=lambda x: (
                    x["days_of_supply"] if x["days_of_supply"] is not None else 999999.0,
                    x["current_stock"],
                ),
                reverse=True,
            )
        elif sort_by == "shortage_asc":
            prio = {"CRITICAL_STOCKOUT": 1, "UNDERSTOCK": 2}
            filtered.sort(
                key=lambda x: (
                    prio.get(x["risk_level"], 9),
                    x["current_stock"],
                    x["days_of_supply"] if x["days_of_supply"] is not None else 999999.0,
                )
            )

        summary: dict[str, Any] = {}
        for it in filtered:
            lvl = it["risk_level"]
            summary.setdefault(lvl, {"count": 0, "total_recommended_order_qty": 0.0})
            summary[lvl]["count"] += 1
            summary[lvl]["total_recommended_order_qty"] += it["recommended_order_qty"]
        return {
            "run_id": self.model_summary["champion_run_id"],
            "total": len(filtered),
            "summary": summary,
            "items": filtered[offset : offset + limit],
        }

    def get_ml_flow_summary(self, warehouse_id: str | None = None, sku_id: str | None = None) -> dict[str, Any]:
        return {
            "series_count": 2,
            "inbound_30d": 1650.0,
            "outbound_30d": 1620.0,
            "latest_closing_stock": 165.0,
        }

    def list_live_products_with_risk(
        self,
        only_at_risk: bool = False,
        limit: int | None = None,
    ) -> dict[str, Any]:
        # 14 synthetic live products: 2 OOS, 6 UNDERSTOCK/CRITICAL, 4 HEALTHY, 2 OVERSTOCK
        items = [
            {"sku": "OOS-001", "name": "Hàng hết 1", "category": "A", "status": "ACTIVE", "quantity_on_hand": 0, "minimum_quantity": 20, "maximum_quantity": 200, "safety_stock": 10, "lead_time_days": 7, "risk_level": "CRITICAL_STOCKOUT", "days_of_supply": 0.0, "recommended_order_qty": 100.0, "is_at_risk": True},
            {"sku": "OOS-002", "name": "Hàng hết 2", "category": "A", "status": "ACTIVE", "quantity_on_hand": 0, "minimum_quantity": 15, "maximum_quantity": 150, "safety_stock": 8, "lead_time_days": 5, "risk_level": "CRITICAL_STOCKOUT", "days_of_supply": 0.0, "recommended_order_qty": 80.0, "is_at_risk": True},
        ]
        for i in range(1, 7):
            items.append(
                {"sku": f"LOW-00{i}", "name": f"Hàng thấp {i}", "category": "B", "status": "ACTIVE", "quantity_on_hand": i * 10, "minimum_quantity": 80, "maximum_quantity": 300, "safety_stock": 30, "lead_time_days": 7, "risk_level": "UNDERSTOCK", "days_of_supply": float(i + 2), "recommended_order_qty": float(100 - i * 10), "is_at_risk": True}
            )
        for i in range(1, 5):
            items.append(
                {"sku": f"OK-00{i}", "name": f"Hàng ổn {i}", "category": "C", "status": "ACTIVE", "quantity_on_hand": 150 + i * 20, "minimum_quantity": 50, "maximum_quantity": 400, "safety_stock": 25, "lead_time_days": 5, "risk_level": "HEALTHY", "days_of_supply": 30.0, "recommended_order_qty": 0.0, "is_at_risk": False}
            )
        for i in range(1, 3):
            items.append(
                {"sku": f"OVR-00{i}", "name": f"Hàng dư {i}", "category": "D", "status": "ACTIVE", "quantity_on_hand": 500 + i * 50, "minimum_quantity": 50, "maximum_quantity": 300, "safety_stock": 20, "lead_time_days": 5, "risk_level": "OVERSTOCK", "days_of_supply": 95.0, "recommended_order_qty": 0.0, "is_at_risk": False}
            )
        at_risk = [it for it in items if it["is_at_risk"]]
        selected = at_risk if only_at_risk else items
        if limit is not None:
            selected = selected[:limit]
        return {
            "available": True,
            "total_products": len(items),
            "active_products": len(items),
            "inactive_products": 0,
            "total_stock_units": sum(it["quantity_on_hand"] for it in items),
            "out_of_stock_products": 2,
            "at_risk_count": len(at_risk),
            "returned_count": len(selected),
            "items": selected,
        }

    def get_risk_items_for_context(
        self,
        context_skus: list[dict[str, str]],
    ) -> list[dict[str, Any]]:
        live = self.list_live_products_with_risk(only_at_risk=False, limit=None)["items"]
        by_sku: dict[str, dict[str, Any]] = {}
        for p in live:
            by_sku[p["sku"].upper()] = {
                "sku_id": p["sku"],
                "warehouse_id": "MAIN_WMS",
                "source_dataset": "wms_live",
                "horizon_days": 14,
                "current_stock": float(p["quantity_on_hand"]),
                "avg_daily_forecast": 5.0,
                "total_forecast_demand": 70.0,
                "demand_std": 1.5,
                "lead_time_days": p["lead_time_days"],
                "safety_stock": float(p["safety_stock"]),
                "reorder_point": float(p["minimum_quantity"]),
                "days_of_supply": p["days_of_supply"],
                "risk_level": p["risk_level"],
                "recommended_order_qty": float(p["recommended_order_qty"]),
                "message": "",
                "evaluated_at": "2026-12-09T14:00:00Z",
            }
        ordered: list[dict[str, Any]] = []
        for entry in context_skus:
            sku = str(entry.get("sku_id", "")).upper()
            if sku in by_sku:
                ordered.append(by_sku[sku])
        return ordered

    def get_operational_inventory_report(
        self,
        *,
        horizon_days: int = 14,
        warehouse_id: str | None = None,
        risk_level: str | None = None,
        stock_status: str | None = None,
        search: str | None = None,
        refresh: bool = False,
    ) -> dict[str, Any]:
        from app.ml.forecaster import load_model_bundle
        from app.services.report_service import apply_report_filters, build_report_from_frames

        assert self.artifacts_dir is not None
        bundle = load_model_bundle(self.artifacts_dir, model_name="champion")
        selected_wh = (warehouse_id or "S001").strip()
        sub = self.df if selected_wh.upper() == "ALL" else self.df[self.df["warehouse_id"] == selected_wh]
        live_map = {
            "OOS-001": {
                "sku": "OOS-001",
                "name": "Hàng hết kho",
                "status": "ACTIVE",
                "category": "Gia dụng",
                "quantity_on_hand": 0.0,
                "minimum_quantity": 20.0,
                "maximum_quantity": 200.0,
                "safety_stock": 10.0,
                "lead_time_days": 7,
            },
            "OVR-001": {
                "sku": "OVR-001",
                "name": "Hàng tồn dư",
                "status": "ACTIVE",
                "category": "Điện tử",
                "quantity_on_hand": 600.0,
                "minimum_quantity": 20.0,
                "maximum_quantity": 200.0,
                "safety_stock": 15.0,
                "lead_time_days": 5,
            },
        }
        base = build_report_from_frames(
            bundle=bundle,
            recent_df=sub,
            horizon_days=horizon_days,
            live_products_map=live_map,
            open_policy_alerts=[{"alert_type": "LOW_STOCK", "status": "NEW", "cnt": 2}],
            selected_warehouse=selected_wh,
        )
        return apply_report_filters(
            base,
            risk_level=risk_level,
            stock_status=stock_status,
            search=search,
        )

    def get_live_wms_summary(self) -> dict[str, Any]:
        return {
            "available": True,
            "total_products": 123,
            "active_products": 120,
            "total_stock_units": 54000,
            "out_of_stock_products": 3,
            "open_alerts": [{"alert_type": "LOW_STOCK", "status": "NEW", "cnt": 5}],
            "transactions": {"total_count": 68841, "total_inbound": 120000, "total_outbound": 66000},
            "lowest_stock_products": [
                {"sku": "SKU-001", "name": "Laptop Stand", "quantity_on_hand": 0, "minimum_quantity": 20, "safety_stock": 10, "lead_time_days": 7}
            ],
        }

    def search_live_product(self, keyword: str) -> list[dict[str, Any]]:
        if "sku-001" in keyword.lower():
            return [
                {
                    "sku": "SKU-001",
                    "name": "Laptop Stand",
                    "status": "ACTIVE",
                    "quantity_on_hand": 0,
                    "minimum_quantity": 20,
                    "maximum_quantity": 200,
                    "safety_stock": 10,
                    "lead_time_days": 7,
                }
            ]
        return []

    def lookup_product_by_code_or_sku(self, code: str) -> dict[str, Any] | None:
        key = code.strip().upper()
        if key in {"P0001", "8930000000001"}:
            return {
                "sku": "P0001",
                "name": "Thiết bị mẫu P0001",
                "category": "Electronics",
                "status": "ACTIVE",
                "quantity_on_hand": 120,
                "minimum_quantity": 30,
                "maximum_quantity": 300,
                "safety_stock": 20,
                "lead_time_days": 7,
                "matched_identifier": "8930000000001" if key == "8930000000001" else None,
                "identifier_type": "BARCODE" if key == "8930000000001" else None,
                "last_inbound_at": "2026-12-10T08:30:00+00:00",
                "last_inbound_qty": 50,
            }
        return None

    def list_live_products_with_inbound(self) -> list[dict[str, Any]]:
        return [
            {
                "sku": "P0001",
                "name": "Thiết bị mẫu P0001",
                "status": "ACTIVE",
                "quantity_on_hand": 120,
                "last_inbound_at": "2026-12-10T08:30:00+00:00",
            },
            {
                "sku": "FOODS_1_001",
                "name": "Bánh quy mẫu 01",
                "status": "ACTIVE",
                "quantity_on_hand": 45,
                "last_inbound_at": None,
            },
        ]

    def get_product_names_map(self) -> dict[str, str]:
        return {
            "P0001": "Thiết bị mẫu P0001",
            "FOODS_1_001": "Bánh quy mẫu 01",
            "OOS-001": "Sản phẩm hết hàng OOS-001",
            "OVR-001": "Sản phẩm tồn dư OVR-001",
        }


@pytest.fixture()
def client(tmp_path: Path) -> TestClient:
    df = _make_mock_demand_df(n_days=75)
    summary = train_and_compare_models(
        df=df, artifacts_dir=tmp_path, val_days=14, n_estimators=20, engine=None
    )
    repo = FakeWmsRepository(df=df, model_summary=summary, artifacts_dir=tmp_path)
    cfg = Settings(database_url="", artifacts_dir=tmp_path)
    app = create_app(settings=cfg, repo_override=repo)  # type: ignore[arg-type]
    return TestClient(app)


def test_health_catalog_and_models_endpoints(client: TestClient) -> None:
    res = client.get("/api/ml/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["database_connected"] is True
    assert body["champion_model_ready"] is True

    cat = client.get("/api/ml/catalog")
    assert cat.status_code == 200
    assert cat.json()["total_series"] == 2
    assert "P0001" in cat.json()["skus"]

    models = client.get("/api/ml/models")
    assert models.status_code == 200
    assert models.json()["champion"]["model_name"] in {"xgboost", "lightgbm"}
    assert len(models.json()["runs"]) == 2


def test_flexible_horizon_forecast_endpoints(client: TestClient) -> None:
    # Test multiple dynamic horizons (7, 21, 60 days — NOT hardcoded to 30!)
    for horizon in (7, 21, 60):
        res = client.post(
            "/api/ml/forecast",
            json={"sku_id": "P0001", "warehouse_id": "S001", "horizon_days": horizon, "lead_time_days": 7},
        )
        assert res.status_code == 200
        data = res.json()
        assert data["horizon_days"] == horizon
        assert len(data["daily_forecasts"]) == horizon
        assert data["total_predicted_demand"] >= 0
        assert "risk_assessment" in data
        assert data["risk_assessment"]["recommended_order_qty"] >= 0

    # GET forecast endpoint with explicit LightGBM selection
    res_get = client.get(
        "/api/ml/forecast",
        params={"sku_id": "P0001", "warehouse_id": "S001", "horizon_days": 10, "model_name": "lightgbm"},
    )
    assert res_get.status_code == 200
    assert res_get.json()["model_name"] == "lightgbm"
    assert len(res_get.json()["daily_forecasts"]) == 10

    # Unknown SKU -> 404
    res_404 = client.post(
        "/api/ml/forecast",
        json={"sku_id": "NON_EXISTENT", "warehouse_id": "S001", "horizon_days": 14},
    )
    assert res_404.status_code == 404

    # Out-of-bounds horizon -> 422 validation error
    res_422 = client.post(
        "/api/ml/forecast",
        json={"sku_id": "P0001", "warehouse_id": "S001", "horizon_days": 0},
    )
    assert res_422.status_code == 422


def test_risk_alerts_endpoint_filtering(client: TestClient) -> None:
    res = client.get("/api/ml/risk-alerts")
    assert res.status_code == 200
    assert res.json()["total"] == 2

    res_crit = client.get("/api/ml/risk-alerts", params={"risk_level": "CRITICAL_STOCKOUT"})
    assert res_crit.status_code == 200
    assert res_crit.json()["total"] == 1
    assert res_crit.json()["items"][0]["sku_id"] == "P0001"


@pytest.mark.parametrize(
    "out_of_scope_msg",
    [
        "Thời tiết Hà Nội hôm nay thế nào?",
        "Ai vô địch World Cup bóng đá?",
        "Hãy viết code JavaScript sắp xếp mảng giúp tôi",
        "Chỉ tôi cách nấu món phở bò ngon",
        "Giá bitcoin hôm nay bao nhiêu?",
        "Kể một câu chuyện cười đi",
    ],
)
def test_chatbot_politely_refuses_out_of_scope_questions(client: TestClient, out_of_scope_msg: str) -> None:
    res = client.post("/api/ml/chat", json={"message": out_of_scope_msg})
    assert res.status_code == 200
    data = res.json()
    assert data["in_scope"] is False
    assert data["intent"] == "OUT_OF_SCOPE"
    assert "Smart WH" in data["reply"]
    assert "Trợ lý AI Kho" in data["reply"]
    assert "WMS" not in data["reply"]
    assert "`" not in data["reply"]
    assert len(data["suggested_questions"]) >= 1
    assert all("LightGBM" not in q and "XGBoost" not in q for q in data["suggested_questions"])


def test_chatbot_answers_in_scope_wms_questions_with_real_data(client: TestClient) -> None:
    # 1. Dynamic horizon SKU forecast via chat
    r_fc = client.post(
        "/api/ml/chat",
        json={"message": "Dự báo nhu cầu mã P0001 tại kho S001 trong 21 ngày tới?"},
    )
    assert r_fc.status_code == 200
    d_fc = r_fc.json()
    assert d_fc["in_scope"] is True
    assert d_fc["intent"] == "SKU_FORECAST"
    assert "21" in d_fc["reply"]
    assert "`" not in d_fc["reply"]
    assert "WMS" not in d_fc["reply"]
    assert d_fc["structured_data"]["horizon_days"] == 21
    assert len(d_fc["structured_data"]["daily_forecasts"]) == 21

    # 2. Risk alerts query — clean table, no raw backticks, no WMS label, no technical ML metrics
    r_risk = client.post(
        "/api/ml/chat",
        json={"message": "Những sản phẩm nào đang có cảnh báo cạn hàng cần nhập gấp?"},
    )
    assert r_risk.status_code == 200
    risk_reply = r_risk.json()["reply"]
    assert r_risk.json()["in_scope"] is True
    assert r_risk.json()["intent"] == "RISK_ALERTS"
    assert "P0001" in risk_reply
    assert "Smart WH" in risk_reply
    assert "WMS" not in risk_reply
    assert "`" not in risk_reply
    assert "| SKU |" in risk_reply
    for forbidden in ("MAE", "RMSE", "MAPE", "wMAPE", "Champion"):
        assert forbidden not in risk_reply

    # 3. Technical model comparison question is kept out of operational Q&A
    r_mod = client.post(
        "/api/ml/chat",
        json={"message": "So sánh MAE và RMSE của mô hình LightGBM và XGBoost"},
    )
    assert r_mod.status_code == 200
    mod_reply = r_mod.json()["reply"]
    assert r_mod.json()["in_scope"] is True
    assert r_mod.json()["intent"] == "MODEL_METRICS"
    for forbidden in ("MAE", "RMSE", "MAPE", "wMAPE", "Champion", "train/val"):
        assert forbidden not in mod_reply

    # 4. Inbound / outbound flow query
    r_flow = client.post(
        "/api/ml/chat",
        json={"message": "Thống kê nhập kho và xuất kho 30 ngày gần nhất?"},
    )
    assert r_flow.status_code == 200
    assert r_flow.json()["in_scope"] is True
    assert r_flow.json()["intent"] == "INBOUND_OUTBOUND"
    assert "`" not in r_flow.json()["reply"]

    # 5. Greeting
    r_hi = client.post("/api/ml/chat", json={"message": "Xin chào, bạn làm được gì?"})
    assert r_hi.status_code == 200
    hi_reply = r_hi.json()["reply"]
    assert r_hi.json()["in_scope"] is True
    assert r_hi.json()["intent"] == "GREETING_HELP"
    assert "Smart WH" in hi_reply
    assert "WMS" not in hi_reply
    assert "LightGBM" not in hi_reply


def test_chatbot_entity_extraction_supports_live_sstorage_skus() -> None:
    sku, wh = extract_entities("Dự báo nhu cầu mã SW-BEP-001 tại kho MAIN_WMS trong 21 ngày tới?")
    assert sku == "SW-BEP-001"
    assert wh == "MAIN_WMS"


def test_chatbot_limit_random_and_high_demand_intents(client: TestClient) -> None:
    assert extract_limit(normalize_text("cho tôi danh sách 20 sản phẩm bán chạy")) == 20
    assert extract_limit(normalize_text("top 15 sản phẩm cần nhập gấp")) == 15
    assert extract_limit(normalize_text("chọn 10 sản phẩm bất kỳ có nguy cơ tồn kho")) == 10
    assert extract_limit(normalize_text("cho 19 cảnh báo hiện có")) == 19
    assert extract_limit(normalize_text("xem 8 đề xuất nhập hàng")) == 8
    # When no explicit item count is given, default standard is Top 10 (never confused with 21 days)
    assert extract_limit(normalize_text("dự báo mã P0001 trong 21 ngày tới")) == 10
    assert extract_limit(normalize_text("sản phẩm bán chạy sắp tới")) == 10
    # Uncapped: 50 and 200 are preserved verbatim (no hardcoded 30 cap!)
    assert extract_limit(normalize_text("liệt kê 50 sản phẩm bán chạy")) == 50
    assert extract_limit(normalize_text("cho tôi danh sách 200 sản phẩm trong kho")) == 200

    assert extract_is_random(normalize_text("chọn 10 sản phẩm bất kỳ có nhu cầu nhập cao")) is True
    assert extract_is_random(normalize_text("top 10 sản phẩm bán chạy")) is False

    # High-demand query within warehouse SKU count (10 <= 14) must be IN_SCOPE
    r_hd = client.post(
        "/api/ml/chat",
        json={"message": "cho tôi danh sách 10 sản phẩm có khả năng bán chạy những ngày sắp tới"},
    )
    assert r_hd.status_code == 200
    d_hd = r_hd.json()
    assert d_hd["in_scope"] is True
    assert d_hd["intent"] == "HIGH_DEMAND_LIST"
    assert d_hd["structured_data"]["requested_limit"] == 10
    assert "WMS" not in d_hd["reply"]
    assert "`" not in d_hd["reply"]
    assert "| # | SKU |" in d_hd["reply"]

    # Random risk / high replenishment need query
    r_rnd = client.post(
        "/api/ml/chat",
        json={"message": "chọn 10 sản phẩm bất kỳ có nguy cơ tồn kho hoặc nhu cầu nhập cao"},
    )
    assert r_rnd.status_code == 200
    d_rnd = r_rnd.json()
    assert d_rnd["in_scope"] is True
    assert d_rnd["intent"] == "RISK_ALERTS"
    assert d_rnd["structured_data"]["requested_limit"] == 10
    assert d_rnd["structured_data"]["randomized"] is True
    assert "WMS" not in d_rnd["reply"]
    assert "`" not in d_rnd["reply"]


def test_chatbot_uncapped_limit_exceeds_total_and_partial_filter(client: TestClient) -> None:
    # 1. Requesting N > total active SKUs (200 > 14 in stub) -> transparently notify user with exact total
    r_over = client.post(
        "/api/ml/chat",
        json={"message": "cho tôi danh sách 200 sản phẩm trong kho"},
    )
    assert r_over.status_code == 200
    d_over = r_over.json()
    assert d_over["in_scope"] is True
    assert d_over["structured_data"]["exceeded_total_skus"] is True
    assert d_over["structured_data"]["requested_limit"] == 200
    assert d_over["structured_data"]["active_skus"] == 14
    assert "200" in d_over["reply"]
    assert "14" in d_over["reply"]
    assert "vượt quá" in d_over["reply"].lower()

    # 2. Requesting N <= total SKUs (12 <= 14) on at-risk filter (only 8 qualifying) -> return exact 8 + clear note, no padding
    r_part = client.post(
        "/api/ml/chat",
        json={"message": "cho tôi 12 sản phẩm đang hết hàng hoặc tồn kho thấp"},
    )
    assert r_part.status_code == 200
    d_part = r_part.json()
    assert d_part["structured_data"]["returned_count"] == 8
    assert len(d_part["last_listed_skus"]) == 8
    assert "8" in d_part["reply"]
    assert "14" in d_part["reply"]
    assert "OK-001" not in d_part["reply"]


def test_chatbot_risk_alerts_three_branches(client: TestClient) -> None:
    # Branch 2: High stock / overstock alert -> STRICTLY OVERSTOCK only, zero CRITICAL/UNDERSTOCK
    r_high = client.post(
        "/api/ml/chat",
        json={"message": "cảnh báo sản phẩm nguy cơ tồn kho cao"},
    )
    assert r_high.status_code == 200
    d_high = r_high.json()
    assert d_high["in_scope"] is True
    assert d_high["intent"] == "RISK_ALERTS"
    assert d_high["structured_data"]["alert_branch"] == "OVERSTOCK_ALERT"
    items_high = d_high["structured_data"]["ml_alerts"]["items"]
    assert len(items_high) >= 1
    assert all(it["risk_level"] == "OVERSTOCK" for it in items_high)
    assert "Cạn hàng nghiêm trọng" not in d_high["reply"]
    assert "Thiếu hàng" not in d_high["reply"]
    assert "Tồn dư thừa" in d_high["reply"]
    assert len(d_high["last_listed_skus"]) == len(items_high)

    # Branch 1: Shortage / stockout alert -> STRICTLY CRITICAL_STOCKOUT & UNDERSTOCK only
    r_short = client.post(
        "/api/ml/chat",
        json={"message": "cảnh báo sản phẩm có nguy cơ thiếu hụt"},
    )
    assert r_short.status_code == 200
    d_short = r_short.json()
    assert d_short["in_scope"] is True
    assert d_short["intent"] == "RISK_ALERTS"
    assert d_short["structured_data"]["alert_branch"] == "SHORTAGE_ALERT"
    items_short = d_short["structured_data"]["ml_alerts"]["items"]
    assert len(items_short) >= 1
    assert all(it["risk_level"] in {"CRITICAL_STOCKOUT", "UNDERSTOCK"} for it in items_short)
    assert "Tồn dư thừa" not in d_short["reply"]
    assert len(d_short["last_listed_skus"]) == len(items_short)

    # Branch 3: General risk overview -> shows all 4 group counts
    r_gen = client.post(
        "/api/ml/chat",
        json={"message": "tổng quan rủi ro tồn kho hiện tại"},
    )
    assert r_gen.status_code == 200
    d_gen = r_gen.json()
    assert d_gen["in_scope"] is True
    assert d_gen["intent"] == "RISK_ALERTS"
    assert d_gen["structured_data"]["alert_branch"] == "GENERAL_RISK_OVERVIEW"
    for label in ("Cạn hàng nghiêm trọng", "Thiếu hàng", "Tồn dư thừa", "Ổn định"):
        assert label in d_gen["reply"]

    # Attention list query: "cho tôi danh sách 9 nhóm sản phẩm cần chú ý"
    r_att = client.post(
        "/api/ml/chat",
        json={"message": "cho tôi danh sách 9 nhóm sản phẩm cần chú ý"},
    )
    assert r_att.status_code == 200
    d_att = r_att.json()
    assert d_att["in_scope"] is True
    assert d_att["intent"] == "RISK_ALERTS"
    assert d_att["structured_data"]["alert_branch"] == "ATTENTION_LIST"
    assert d_att["structured_data"]["requested_limit"] == 9
    first_line = d_att["reply"].splitlines()[0]
    assert "sản phẩm cần chú ý" in first_line
    assert "Tổng số SKU:" not in d_att["reply"]
    assert "Tổng tồn kho:" not in d_att["reply"]
    assert "Số lượng & danh sách sản phẩm hiện có" not in d_att["reply"]

    # High-risk inventory wording: "cho tôi 19 sản phẩm có nguy cơ cao về tồn kho" (within 14-SKU stub -> use 10)
    r_hr = client.post(
        "/api/ml/chat",
        json={"message": "cho tôi 10 sản phẩm có nguy cơ cao về tồn kho"},
    )
    assert r_hr.status_code == 200
    d_hr = r_hr.json()
    assert d_hr["in_scope"] is True
    assert d_hr["intent"] == "RISK_ALERTS"
    assert d_hr["structured_data"]["alert_branch"] == "OVERSTOCK_ALERT"
    assert all(it["risk_level"] == "OVERSTOCK" for it in d_hr["structured_data"]["ml_alerts"]["items"])
    assert "nguy cơ cao về tồn kho" in d_hr["reply"].splitlines()[0]
    assert "ưu tiên xử lý trên toàn kho" not in d_hr["reply"]
    assert "Cạn hàng nghiêm trọng" not in d_hr["reply"]


def test_chatbot_enhanced_memory_ordinal_horizon_and_image_lookup(client: TestClient) -> None:
    # Turn 1: Forecast P0001 for 14 days -> memory stores last_sku='P0001', last_warehouse='S001'
    t1 = client.post("/api/ml/chat", json={"message": "Dự báo mã P0001 tại kho S001 trong 14 ngày tới"})
    assert t1.status_code == 200
    d1 = t1.json()
    mem1 = d1["memory"]
    assert mem1["last_sku"] == "P0001"
    assert mem1["last_warehouse"] == "S001"
    assert mem1["last_horizon_days"] == 14
    assert mem1["turn_count"] == 1

    # Turn 2: Horizon-only follow-up ("còn 30 ngày thì sao?") remembers P0001 automatically!
    t2 = client.post(
        "/api/ml/chat",
        json={
            "message": "còn 30 ngày thì sao?",
            "context_skus": d1["last_listed_skus"],
            "memory": mem1,
        },
    )
    assert t2.status_code == 200
    d2 = t2.json()
    assert d2["in_scope"] is True
    assert d2["intent"] == "SKU_FORECAST"
    assert d2["structured_data"]["sku_id"] == "P0001"
    assert d2["structured_data"]["horizon_days"] == 30
    assert d2["memory"]["last_horizon_days"] == 30
    assert d2["memory"]["turn_count"] == 2

    # Turn 3: Ordinal reference from a listed result ("chi tiết mã thứ 2")
    t3 = client.post(
        "/api/ml/chat",
        json={
            "message": "xem mã thứ 2",
            "context_skus": [
                {"sku_id": "P0001", "warehouse_id": "S001"},
                {"sku_id": "FOODS_1_001", "warehouse_id": "CA_1"},
            ],
            "memory": d2["memory"],
        },
    )
    assert t3.status_code == 200
    d3 = t3.json()
    assert d3["in_scope"] is True
    assert "FOODS_1_001" in d3["reply"]
    assert d3["memory"]["last_sku"] == "FOODS_1_001"

    # Turn 4: Memory summary recall
    t4 = client.post(
        "/api/ml/chat",
        json={
            "message": "tóm tắt cuộc trò chuyện, bạn đang nhớ những gì?",
            "context_skus": d3["last_listed_skus"],
            "memory": d3["memory"],
        },
    )
    assert t4.status_code == 200
    d4 = t4.json()
    assert d4["intent"] == "MEMORY_SUMMARY"
    assert "FOODS_1_001" in d4["reply"]

    # Turn 5: Image attachment lookup with detected barcode/SKU
    t5 = client.post(
        "/api/ml/chat",
        json={
            "message": "",
            "images": [
                {
                    "name": "tem-kho.jpg",
                    "mime_type": "image/jpeg",
                    "size_bytes": 12345,
                    "detected_code": "P0001",
                }
            ],
            "memory": d4["memory"],
        },
    )
    assert t5.status_code == 200
    d5 = t5.json()
    assert d5["in_scope"] is True
    assert d5["intent"] == "IMAGE_LOOKUP"
    assert "P0001" in d5["reply"]
    assert d5["memory"]["last_sku"] == "P0001"


def test_chatbot_camera_scan_and_receipt_ocr_cross_check(client: TestClient) -> None:
    from app.services.receipt_ocr import parse_receipt_text_against_catalog

    # 1. Camera scan by Barcode identifier -> resolves SKU, stock, VN inbound datetime & status
    r_scan = client.post(
        "/api/ml/chat",
        json={"message": "Quét mã sản phẩm: 8930000000001", "scanned_code": "8930000000001"},
    )
    assert r_scan.status_code == 200
    d_scan = r_scan.json()
    assert d_scan["in_scope"] is True
    assert d_scan["intent"] == "SCAN_LOOKUP"
    assert "P0001" in d_scan["reply"]
    assert "Thiết bị mẫu P0001" in d_scan["reply"]
    assert "15:30 10/12/2026" in d_scan["reply"]
    assert "Đang hoạt động" in d_scan["reply"]
    assert d_scan["memory"]["last_sku"] == "P0001"

    # 2. Receipt parser with invoice print time present
    sample_catalog = [
        {"sku": "WW2123", "name": "Bàn chải 1355", "status": "ACTIVE", "quantity_on_hand": 2, "last_inbound_at": "2026-12-08T08:30:00+00:00"},
        {"sku": "SW-BEP-001", "name": "Nồi inox 3 đáy", "status": "ACTIVE", "quantity_on_hand": 90, "last_inbound_at": None},
    ]
    ocr_with_time = (
        "HOA DON BAN HANG SMARTWH\n"
        "Ngay in: 16/12/2026 13:45\n"
        "1. WW2123 Ban chai 1355   SL: 15\n"
        "2. Noi inox 3 day   SL: 4\n"
    )
    parsed = parse_receipt_text_against_catalog(ocr_text=ocr_with_time, catalog_products=sample_catalog)
    assert parsed["invoice_time"] == "16/12/2026 13:45"
    assert parsed["matched_count"] == 2
    by_sku = {it["sku_id"]: it for it in parsed["items"]}
    assert by_sku["WW2123"]["receipt_qty"] == 15
    assert by_sku["WW2123"]["current_stock"] == 2
    assert by_sku["WW2123"]["last_inbound_at"] == "15:30 08/12/2026"
    assert by_sku["SW-BEP-001"]["receipt_qty"] == 4
    assert by_sku["SW-BEP-001"]["last_inbound_at"] == "Chưa có dữ liệu nhập kho"

    # 3. Receipt parser WITHOUT invoice print time -> must explicitly say "Không hiển thị trên ảnh"
    parsed_no_time = parse_receipt_text_against_catalog(
        ocr_text="1. WW2123 Ban chai 1355 x 10",
        catalog_products=sample_catalog,
    )
    assert parsed_no_time["invoice_time"] == "Không hiển thị trên ảnh"
    assert parsed_no_time["items"][0]["receipt_qty"] == 10

    # 4. End-to-end receipt mode chat endpoint (caption fallback when no image bytes in stub test)
    r_rec = client.post(
        "/api/ml/chat",
        json={
            "message": "Ngay in: 16/12/2026 14:00\n1. P0001 Thiet bi mau P0001 SL: 18",
            "images": [{"name": "bien-lai.jpg", "mime_type": "image/jpeg", "size_bytes": 5000, "mode": "receipt"}],
        },
    )
    assert r_rec.status_code == 200
    d_rec = r_rec.json()
    assert d_rec["intent"] == "RECEIPT_ANALYSIS"
    assert "16/12/2026 14:00" in d_rec["reply"]
    assert "P0001" in d_rec["reply"]
    assert "15:30 10/12/2026" in d_rec["reply"]
    assert "| # | Tên sản phẩm / SKU | SL trên biên lai | Tồn kho hiện tại | Ngày giờ nhập gần nhất | Thời gian in hóa đơn |" in d_rec["reply"]


def test_chatbot_inventory_count_and_low_stock_rules(client: TestClient) -> None:
    # 1. "số lượng sản phẩm hiện có trong kho" -> full count + ALL 14 items (not truncated to 5!)
    r_all = client.post("/api/ml/chat", json={"message": "số lượng sản phẩm hiện có trong kho"})
    assert r_all.status_code == 200
    d_all = r_all.json()
    assert d_all["in_scope"] is True
    assert d_all["intent"] == "STOCK_LOOKUP"
    assert d_all["structured_data"]["total_products"] == 14
    assert d_all["structured_data"]["returned_count"] == 14
    assert "OVR-002" in d_all["reply"]
    assert "OOS-001" in d_all["reply"]

    # 2. "các sản phẩm nào đang hết hàng hoặc tồn kho thấp nhất" -> at least 10 items, OOS first
    r_lowest = client.post(
        "/api/ml/chat",
        json={"message": "các sản phẩm nào đang hết hàng hoặc tồn kho thấp nhất"},
    )
    assert r_lowest.status_code == 200
    d_lowest = r_lowest.json()
    assert d_lowest["in_scope"] is True
    assert d_lowest["structured_data"]["returned_count"] == 10
    assert d_lowest["structured_data"]["items"][0]["quantity_on_hand"] == 0
    assert d_lowest["structured_data"]["items"][1]["quantity_on_hand"] == 0

    # 3. "các sản phẩm nào đang hết hàng hoặc tồn kho thấp" (no "nhất") -> ALL OOS + ALL at-risk ascending, NO HEALTHY/OVERSTOCK
    r_low_risk = client.post(
        "/api/ml/chat",
        json={"message": "các sản phẩm nào đang hết hàng hoặc tồn kho thấp"},
    )
    assert r_low_risk.status_code == 200
    d_low = r_low_risk.json()
    assert d_low["in_scope"] is True
    items = d_low["structured_data"]["items"]
    assert len(items) == 8  # 2 OOS + 6 UNDERSTOCK
    assert all(it["risk_level"] in {"CRITICAL_STOCKOUT", "UNDERSTOCK"} for it in items)
    assert all(it["risk_level"] not in {"HEALTHY", "OVERSTOCK"} for it in items)
    qtys = [it["quantity_on_hand"] for it in items]
    assert qtys == sorted(qtys)
    assert "OK-001" not in d_low["reply"]
    assert "OVR-001" not in d_low["reply"]


def test_chatbot_action_recommendations_and_context_followup(client: TestClient) -> None:
    # Turn 1: list 10 lowest-stock items -> returns last_listed_skus (2 OOS + 6 UNDERSTOCK + 2 HEALTHY)
    t1 = client.post(
        "/api/ml/chat",
        json={"message": "các sản phẩm nào đang hết hàng hoặc tồn kho thấp nhất"},
    )
    assert t1.status_code == 200
    d1 = t1.json()
    ctx = d1["last_listed_skus"]
    assert len(ctx) == 10
    assert ctx[0]["sku_id"] == "OOS-001"

    # Turn 2: follow-up asking for action recommendations on the exact 10 SKUs above
    t2 = client.post(
        "/api/ml/chat",
        json={
            "message": "đề xuất xử lý cho 10 sản phẩm trên",
            "context_skus": ctx,
        },
    )
    assert t2.status_code == 200
    d2 = t2.json()
    assert d2["in_scope"] is True
    assert d2["intent"] == "ACTION_RECOMMENDATION"
    assert d2["structured_data"]["used_context"] is True
    assert d2["structured_data"]["returned_count"] == 10
    assert [it["sku_id"] for it in d2["structured_data"]["items"]] == [c["sku_id"] for c in ctx]
    assert "Nhập khẩn cấp" in d2["reply"]
    assert "Nhập bổ sung" in d2["reply"]
    assert "Duy trì theo dõi (0)" in d2["reply"]
    assert "WMS" not in d2["reply"]
    assert "`" not in d2["reply"]

    # Turn 3: explicit overstock action recommendation (must NOT reuse previous low-stock context)
    t3 = client.post(
        "/api/ml/chat",
        json={
            "message": "đề xuất xử lý hàng tồn dư thừa",
            "context_skus": ctx,
        },
    )
    assert t3.status_code == 200
    d3 = t3.json()
    assert d3["in_scope"] is True
    assert d3["intent"] == "ACTION_RECOMMENDATION"
    assert d3["structured_data"]["used_context"] is False
    assert "Tạm ngừng nhập (0)" in d3["reply"]
    assert "điều chuyển" in d3["reply"]
    assert "OVR-001" in d3["reply"]


def test_operational_inventory_report_endpoint_flexible_horizon_and_filters(client: TestClient) -> None:
    # Verify flexible horizons (7, 21, 30 days) and absence of technical ML metrics
    for h in (7, 21, 30):
        res = client.get("/api/ml/reports/inventory", params={"horizon_days": h, "warehouse_id": "ALL"})
        assert res.status_code == 200
        body = res.json()
        assert body["system_name"] == "Smart WH"
        assert body["horizon_days"] == h
        assert body["forecast_summary"]["horizon_days"] == h
        assert body["flow_summary"]["period_days"] == h
        assert body["total_items"] == len(body["items"])
        assert body["total_items"] >= 4  # P0001, FOODS_1_001, OOS-001, OVR-001

        raw_json = res.text.lower()
        for forbidden in ('"mae"', '"rmse"', '"mape"', '"wmape"', '"champion"', '"train_rows"', '"val_rows"'):
            assert forbidden not in raw_json

        by_sku = {it["sku_id"]: it for it in body["items"]}
        assert by_sku["OOS-001"]["is_out_of_stock"] is True
        assert by_sku["OOS-001"]["risk_level"] == "CRITICAL_STOCKOUT"
        assert "Nhập khẩn cấp" in by_sku["OOS-001"]["recommended_action"]
        assert by_sku["OVR-001"]["risk_level"] == "OVERSTOCK"
        assert by_sku["OVR-001"]["recommended_order_qty"] == 0.0
        assert "Tạm ngừng nhập (0)" in by_sku["OVR-001"]["recommended_action"]

    # Filter by stock_status=OUT_OF_STOCK
    r_oos = client.get(
        "/api/ml/reports/inventory",
        params={"horizon_days": 14, "warehouse_id": "ALL", "stock_status": "OUT_OF_STOCK"},
    )
    assert r_oos.status_code == 200
    assert [it["sku_id"] for it in r_oos.json()["items"]] == ["OOS-001"]

    # Filter by risk_level=OVERSTOCK + search
    r_ovr = client.get(
        "/api/ml/reports/inventory",
        params={"horizon_days": 14, "warehouse_id": "ALL", "risk_level": "OVERSTOCK", "search": "tồn dư"},
    )
    assert r_ovr.status_code == 200
    assert [it["sku_id"] for it in r_ovr.json()["items"]] == ["OVR-001"]


def test_persistent_chat_sessions_and_ordinal_list_grounding(client: TestClient) -> None:
    uid = "staff-test-uuid-01"

    # 1. Create a persistent chat session
    s_res = client.post("/api/ml/chat/sessions", json={"user_id": uid, "title": "Cuộc trò chuyện mới"})
    assert s_res.status_code == 200
    sid = s_res.json()["session_id"]

    # 2. Turn 1: request a list of products -> response must persist 1-based listed_items
    t1 = client.post(
        "/api/ml/chat",
        json={"session_id": sid, "user_id": uid, "message": "tổng quan rủi ro tồn kho hiện tại"},
    )
    assert t1.status_code == 200
    d1 = t1.json()
    assert d1["session_id"] == sid
    assert d1["user_sequence_no"] == 1
    assert d1["assistant_sequence_no"] == 2
    listed = d1["listed_items"]
    assert len(listed) >= 2
    assert [it["position"] for it in listed] == list(range(1, len(listed) + 1))
    sku_1 = listed[0]["sku_id"]
    sku_2 = listed[1]["sku_id"]

    # 3. Turn 2: ask for item #2 WITHOUT passing context_skus from client (server reloads from DB!)
    t2 = client.post(
        "/api/ml/chat",
        json={"session_id": sid, "user_id": uid, "message": "Sản phẩm thứ 2 trên đó là sản phẩm gì?"},
    )
    assert t2.status_code == 200
    d2 = t2.json()
    assert d2["in_scope"] is True
    assert d2["intent"] == "ORDINAL_ITEM_LOOKUP"
    assert d2["structured_data"]["position"] == 2
    assert d2["structured_data"]["sku_id"] == sku_2
    assert sku_2 in d2["reply"]
    # Grounded list stays intact after ordinal lookup
    assert len(d2["listed_items"]) == len(listed)
    assert d2["listed_items"][0]["sku_id"] == sku_1

    # 4. Turn 3: ask for item #1 ("con thứ 1 lúc nãy") -> must still reference exact #1!
    t3 = client.post(
        "/api/ml/chat",
        json={"session_id": sid, "user_id": uid, "message": "Tồn kho của con thứ 1 lúc nãy bao nhiêu?"},
    )
    assert t3.status_code == 200
    d3 = t3.json()
    assert d3["intent"] == "ORDINAL_ITEM_LOOKUP"
    assert d3["structured_data"]["position"] == 1
    assert d3["structured_data"]["sku_id"] == sku_1
    assert sku_1 in d3["reply"]

    # 5. Turn 4: out-of-bounds ordinal (#7 when list has fewer than 7 items)
    t4 = client.post(
        "/api/ml/chat",
        json={"session_id": sid, "user_id": uid, "message": "Dựa vào số liệu trên đã cho, cho xem sản phẩm thứ 7"},
    )
    assert t4.status_code == 200
    d4 = t4.json()
    assert d4["in_scope"] is True
    assert d4["intent"] == "ORDINAL_OUT_OF_BOUNDS"
    assert d4["structured_data"]["requested_position"] == 7
    assert d4["structured_data"]["available_count"] == len(listed)
    assert f"chỉ có **{len(listed)}**" in d4["reply"]
    assert sku_1 in d4["reply"]
    assert sku_2 in d4["reply"]

    # 6. Reload full session history (simulates F5 / re-login) -> all 8 messages in exact sequence order
    reloaded = client.get(f"/api/ml/chat/sessions/{sid}", params={"user_id": uid})
    assert reloaded.status_code == 200
    detail = reloaded.json()
    assert detail["session_id"] == sid
    assert len(detail["messages"]) == 8
    assert [m["sequence_no"] for m in detail["messages"]] == [1, 2, 3, 4, 5, 6, 7, 8]
    assert [m["role"] for m in detail["messages"]] == [
        "user", "assistant", "user", "assistant", "user", "assistant", "user", "assistant"
    ]
    assert len(detail["messages"][1]["listed_items"]) == len(listed)

    # 7. Rename / pin session & manage ai_user_memories
    p_res = client.patch(
        f"/api/ml/chat/sessions/{sid}",
        json={"user_id": uid, "title": "Kiểm tra tồn kho ca sáng", "pinned": True},
    )
    assert p_res.status_code == 200
    assert p_res.json()["pinned"] is True
    assert p_res.json()["title"] == "Kiểm tra tồn kho ca sáng"

    m_up = client.post(
        "/api/ml/chat/memories",
        json={"user_id": uid, "memory_key": "ưu_tiên_kho", "memory_value": "Theo dõi nhóm hết hàng trước"},
    )
    assert m_up.status_code == 200
    mem_id = m_up.json()["id"]

    m_list = client.get("/api/ml/chat/memories", params={"user_id": uid})
    assert m_list.status_code == 200
    assert any(m["memory_key"] == "ưu_tiên_kho" for m in m_list.json()["memories"])

    assert client.delete(f"/api/ml/chat/memories/{mem_id}", params={"user_id": uid}).status_code == 200
    assert client.delete(f"/api/ml/chat/sessions/{sid}", params={"user_id": uid}).status_code == 200
    assert client.get(f"/api/ml/chat/sessions/{sid}", params={"user_id": uid}).status_code == 404


def test_chatbot_always_includes_product_name_with_sku(client: TestClient) -> None:
    # 1. Single SKU stock lookup must include product name in heading
    r_stock = client.post("/api/ml/chat", json={"message": "Kiểm tra tồn kho mã P0001"})
    assert r_stock.status_code == 200
    assert "Thiết bị mẫu P0001" in r_stock.json()["reply"]

    # 2. Single SKU forecast must include product name
    r_fc = client.post("/api/ml/chat", json={"message": "Dự báo nhu cầu mã P0001 trong 14 ngày tới"})
    assert r_fc.status_code == 200
    assert "Thiết bị mẫu P0001" in r_fc.json()["reply"]

    # 3. Risk alerts table must include Sản phẩm column & real product names
    r_risk = client.post("/api/ml/chat", json={"message": "Tổng quan rủi ro tồn kho hiện tại"})
    assert r_risk.status_code == 200
    assert "| Sản phẩm |" in r_risk.json()["reply"]
    assert "Thiết bị mẫu P0001" in r_risk.json()["reply"]

    # 4. High demand table must include Sản phẩm column & real product names
    r_hd = client.post("/api/ml/chat", json={"message": "Cho tôi danh sách 5 sản phẩm bán chạy sắp tới"})
    assert r_hd.status_code == 200
    assert "| Sản phẩm |" in r_hd.json()["reply"]
    assert "Thiết bị mẫu P0001" in r_hd.json()["reply"]

    # 5. Action recommendation table must include Sản phẩm column & real product names
    r_act = client.post("/api/ml/chat", json={"message": "Đề xuất nhập hàng cho kho"})
    assert r_act.status_code == 200
    assert "| Sản phẩm |" in r_act.json()["reply"]
    assert "Thiết bị mẫu P0001" in r_act.json()["reply"]


def test_auto_report_in_chat_shares_report_data_and_supports_ordinal_followup(client: TestClient) -> None:
    uid = "report-chat-user-01"
    sid = client.post("/api/ml/chat/sessions", json={"user_id": uid}).json()["session_id"]

    # Fetch ground-truth /reports data for 21 days (default scope MAIN_WMS)
    raw_report = client.get("/api/ml/reports/inventory", params={"horizon_days": 21, "warehouse_id": "MAIN_WMS"}).json()
    expected_skus = [it["sku_id"] for it in raw_report["items"]]
    assert len(expected_skus) >= 2

    # Turn 1: Trigger in-chat auto report
    t1 = client.post(
        "/api/ml/chat",
        json={
            "session_id": sid,
            "user_id": uid,
            "message": "Lập báo cáo vận hành kho tự động kỳ 21 ngày tới",
        },
    )
    assert t1.status_code == 200
    d1 = t1.json()
    assert d1["in_scope"] is True
    assert d1["intent"] == "AUTO_REPORT"
    assert d1["structured_data"]["report_link"] == "/reports"
    assert d1["structured_data"]["horizon_days"] == 21
    assert "Báo cáo vận hành kho tự động — Kỳ 21 ngày tới" in d1["reply"]
    assert "1. " in d1["reply"] and "2. " in d1["reply"]
    for forbidden in ("LightGBM", "XGBoost", "wMAPE", "RMSE", "MAE", "Champion"):
        assert forbidden not in d1["reply"]

    # Order must match /reports exactly without reshuffling
    chat_listed_skus = [it["sku_id"] for it in d1["listed_items"]]
    assert chat_listed_skus == expected_skus[: len(chat_listed_skus)]

    # Turn 2: Follow-up ordinal question in the same chat thread -> exact #2 item from the report
    t2 = client.post(
        "/api/ml/chat",
        json={
            "session_id": sid,
            "user_id": uid,
            "message": "sản phẩm thứ 2 trên đó là sản phẩm gì?",
        },
    )
    assert t2.status_code == 200
    d2 = t2.json()
    assert d2["intent"] == "ORDINAL_ITEM_LOOKUP"
    assert d2["structured_data"]["position"] == 2
    assert d2["structured_data"]["sku_id"] == expected_skus[1]
    assert expected_skus[1] in d2["reply"]

    # Reload session -> metadata.report_link is persisted for F5 restore
    reloaded = client.get(f"/api/ml/chat/sessions/{sid}", params={"user_id": uid}).json()
    assert reloaded["messages"][1]["intent"] == "AUTO_REPORT"
    assert reloaded["messages"][1]["metadata"]["report_link"] == "/reports"
    assert reloaded["messages"][1]["metadata"]["horizon_days"] == 21


@pytest.mark.parametrize(
    "typo_msg,expected_intent",
    [
        ("xin chhafo", "GREETING_HELP"),
        ("chaoo bann", "GREETING_HELP"),
        ("xinchao", "GREETING_HELP"),
        ("helo", "GREETING_HELP"),
        ("tonf kho hien tai", "STOCK_LOOKUP"),
        ("lap bao caao tu dong 7 ngya", "AUTO_REPORT"),
        ("canh baos sanr pham het hanfg", "RISK_ALERTS"),
        ("cho toi 5 sanr phamar ban chajy", "HIGH_DEMAND_LIST"),
        ("duwj baos ma P0001 trong 14 ngya", "SKU_FORECAST"),
    ],
)
def test_chatbot_understands_vietnamese_telex_and_typos(
    client: TestClient, typo_msg: str, expected_intent: str
) -> None:
    res = client.post("/api/ml/chat", json={"message": typo_msg})
    assert res.status_code == 200
    body = res.json()
    assert body["in_scope"] is True, f"Failed for '{typo_msg}': {body}"
    assert body["intent"] == expected_intent, f"Expected {expected_intent} for '{typo_msg}', got {body['intent']}"


def test_receipt_ocr_falls_back_to_tesseract_on_linux(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.services import receipt_ocr

    monkeypatch.setattr(receipt_ocr, "_run_gemini_vision_receipt", lambda raw, mime: None)
    monkeypatch.setattr(receipt_ocr, "_run_windows_winrt_ocr", lambda raw, suffix=".png": "")
    monkeypatch.setattr(
        receipt_ocr,
        "_run_tesseract_ocr",
        lambda raw, suffix=".png": "Ngay in: 16/12/2026 10:15\n1. P0001 Thiet bi mau P0001 SL: 4",
    )

    dummy_data_url = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
    res = receipt_ocr.analyze_receipt_images(
        images=[{"data_url": dummy_data_url, "name": "receipt.png"}],
        catalog_products=[
            {
                "sku": "P0001",
                "name": "Thiết bị mẫu P0001",
                "status": "ACTIVE",
                "quantity_on_hand": 120,
                "last_inbound_at": "2026-12-10T08:30:00+00:00",
            }
        ],
    )
    assert res["ocr_engine"] == "tesseract_ocr"
    assert res["invoice_time"] == "16/12/2026 10:15"
    assert res["matched_count"] == 1
    assert res["items"][0]["sku_id"] == "P0001"
    assert res["items"][0]["receipt_qty"] == 4
