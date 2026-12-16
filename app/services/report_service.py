"""Operational inventory & AI recommendation report service for Smart WH.

Combines real warehouse balances/policies/transactions (public schema) with flexible-horizon
demand forecasts and actionable stock recommendations. Intentionally excludes technical ML
model evaluation metrics (MAE/RMSE/MAPE/wMAPE/Champion/train-val counts).
"""

from __future__ import annotations

import threading
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import text
from sqlalchemy.engine import Engine

from app.ml.features import build_next_step_feature_vector
from app.ml.forecaster import MAX_HORIZON_DAYS, MIN_HORIZON_DAYS, load_model_bundle
from app.ml.risk import assess_inventory_risk

RISK_LABELS_VI: dict[str, str] = {
    "CRITICAL_STOCKOUT": "Cạn hàng nghiêm trọng",
    "UNDERSTOCK": "Thiếu hàng",
    "OVERSTOCK": "Tồn dư thừa",
    "HEALTHY": "Ổn định",
}

RISK_PRIORITY: dict[str, int] = {
    "CRITICAL_STOCKOUT": 1,
    "UNDERSTOCK": 2,
    "OVERSTOCK": 3,
    "HEALTHY": 4,
}

_CACHE_LOCK = threading.Lock()
_REPORT_CACHE: dict[tuple[str, int], tuple[float, dict[str, Any]]] = {}
_SNAPSHOT_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
_CACHE_TTL_SECONDS = 300.0
_SNAPSHOT_HISTORY_DAYS = 90


def clear_report_cache(warehouse_key: str | None = None) -> None:
    with _CACHE_LOCK:
        if warehouse_key is None:
            _REPORT_CACHE.clear()
            _SNAPSHOT_CACHE.clear()
        else:
            wk = warehouse_key.upper()
            _SNAPSHOT_CACHE.pop(wk, None)
            for k in [key for key in _REPORT_CACHE if key[0] == wk]:
                _REPORT_CACHE.pop(k, None)


def warehouse_display_label(warehouse_id: str | None) -> str:
    if not warehouse_id:
        return "Kho chính"
    if str(warehouse_id).upper() == "MAIN_WMS":
        return "Kho chính (Smart WH)"
    return str(warehouse_id)


def build_action_recommendation(risk_level: str, recommended_order_qty: float) -> tuple[str, str, str]:
    """Return (action_code, recommended_action, short_action) for manager approval."""
    lvl = str(risk_level or "HEALTHY").upper()
    qty = int(round(max(float(recommended_order_qty or 0.0), 0.0)))
    if lvl == "CRITICAL_STOCKOUT":
        label = f"Nhập khẩn cấp +{qty:,} đơn vị" if qty > 0 else "Kiểm tra nhập khẩn cấp"
        return "IMPORT_URGENT", label, "Nhập khẩn cấp"
    if lvl == "UNDERSTOCK":
        label = f"Nhập bổ sung +{qty:,} đơn vị" if qty > 0 else "Theo dõi bổ sung"
        return "IMPORT_REPLENISH", label, "Nhập bổ sung"
    if lvl == "OVERSTOCK":
        return (
            "HOLD_OVERSTOCK",
            "Tạm ngừng nhập (0) · Ưu tiên đẩy xuất / điều chuyển nội bộ",
            "Hạn chế / tạm ngừng nhập",
        )
    return "MONITOR", "Duy trì theo dõi định kỳ (0)", "Duy trì theo dõi"


def build_report_from_frames(
    *,
    bundle: dict[str, Any],
    recent_df: pd.DataFrame,
    horizon_days: int = 14,
    live_products_map: dict[str, dict[str, Any]] | None = None,
    open_policy_alerts: list[dict[str, Any]] | None = None,
    live_tx_period: dict[str, Any] | None = None,
    available_warehouses: list[dict[str, Any]] | None = None,
    selected_warehouse: str = "MAIN_WMS",
) -> dict[str, Any]:
    """Compute full operational report + flexible-horizon AI recommendations from DataFrames."""
    if not isinstance(horizon_days, int) or not (MIN_HORIZON_DAYS <= horizon_days <= MAX_HORIZON_DAYS):
        raise ValueError(
            f"horizon_days must be an integer between {MIN_HORIZON_DAYS} and {MAX_HORIZON_DAYS}, got {horizon_days!r}"
        )

    encoder = bundle["encoder"]
    model = bundle["model"]
    live_map = live_products_map or {}

    series_states: list[dict[str, Any]] = []
    if not recent_df.empty:
        for (src, wh, sku), grp in recent_df.groupby(
            ["source_dataset", "warehouse_id", "sku_id"], sort=True
        ):
            g = grp.copy()
            g["date"] = pd.to_datetime(g["date"]).dt.date
            g = g.sort_values("date")

            outbound_hist = [max(float(v), 0.0) for v in g["outbound_qty"].tolist()]
            inbound_hist = [max(float(v), 0.0) for v in g["inbound_qty"].tolist()]
            closing_hist = [max(float(v), 0.0) for v in g["closing_stock"].tolist()]

            recent_28 = outbound_hist[-28:]
            hist_std = float(np.std(recent_28, ddof=1)) if len(recent_28) > 1 else 0.0

            period_in = float(sum(inbound_hist[-horizon_days:]))
            period_out = float(sum(outbound_hist[-horizon_days:]))
            opening_idx = max(0, len(closing_hist) - horizon_days)
            opening_stock = float(closing_hist[opening_idx]) if closing_hist else 0.0
            latest_closing = float(closing_hist[-1]) if closing_hist else 0.0

            cat = (
                str(g["category"].iloc[-1])
                if "category" in g.columns and pd.notna(g["category"].iloc[-1])
                else "—"
            )
            series_states.append(
                {
                    "src": str(src),
                    "wh": str(wh),
                    "sku": str(sku),
                    "category": cat,
                    "last_date": g["date"].iloc[-1],
                    "current_stock": latest_closing,
                    "opening_stock": opening_stock,
                    "period_inbound": period_in,
                    "period_outbound": period_out,
                    "hist_std": hist_std,
                    "meta_codes": encoder.encode_meta(str(src), str(wh), str(sku), cat if cat != "—" else None),
                    "buffer": list(outbound_hist[-60:]),
                    "preds": [],
                    "dates": [],
                }
            )

    # Vectorized recursive multi-step forecast (exactly `horizon_days` model.predict calls)
    if series_states:
        for step in range(1, horizon_days + 1):
            x_rows = []
            for st in series_states:
                target_d: date = st["last_date"] + timedelta(days=step)
                st["dates"].append(target_d)
                x_rows.append(
                    build_next_step_feature_vector(
                        history_outbound=st["buffer"],
                        target_date=target_d,
                        meta_codes=st["meta_codes"],
                        is_promotion=False,
                    )[0]
                )
            x_batch = np.asarray(x_rows, dtype=float)
            y_pred = np.maximum(np.asarray(model.predict(x_batch), dtype=float), 0.0)
            for st, val in zip(series_states, y_pred):
                v = float(val)
                st["preds"].append(v)
                st["buffer"].append(v)

    # Build item rows with operational policies + risk assessment
    items: list[dict[str, Any]] = []
    daily_totals_by_date: dict[date, float] = {}
    seen_live_skus: set[str] = set()

    for st in series_states:
        sku_id = st["sku"]
        wh_id = st["wh"]
        src = st["src"]
        live_info = live_map.get(sku_id) if src == "wms_live" else None
        if live_info is not None:
            seen_live_skus.add(sku_id)

        eff_stock = float(live_info["quantity_on_hand"]) if live_info else float(st["current_stock"])
        eff_lead = (
            int(live_info["lead_time_days"])
            if live_info and live_info.get("lead_time_days") is not None
            else 7
        )
        min_q = live_info.get("minimum_quantity") if live_info else None
        max_q = live_info.get("maximum_quantity") if live_info else None
        pol_safety = live_info.get("safety_stock") if live_info else None

        risk = assess_inventory_risk(
            sku_id=sku_id,
            warehouse_id=wh_id,
            source_dataset=src,
            current_stock=eff_stock,
            forecast_daily_values=st["preds"],
            historical_demand_std=st["hist_std"],
            lead_time_days=eff_lead,
            policy_max_stock=max_q,
            policy_min_stock=min_q,
            policy_safety_stock=pol_safety,
        )

        peak_idx = int(np.argmax(st["preds"])) if st["preds"] else 0
        peak_val = round(float(st["preds"][peak_idx]), 2) if st["preds"] else 0.0
        peak_date_str = st["dates"][peak_idx].isoformat() if st["dates"] else None

        for d_val, p_val in zip(st["dates"], st["preds"]):
            daily_totals_by_date[d_val] = daily_totals_by_date.get(d_val, 0.0) + float(p_val)

        action_code, rec_action, short_action = build_action_recommendation(
            risk.risk_level, risk.recommended_order_qty
        )

        items.append(
            {
                "sku_id": sku_id,
                "product_name": (
                    str(live_info["name"]) if live_info and live_info.get("name") else sku_id
                ),
                "category": (
                    str(live_info["category"])
                    if live_info and live_info.get("category")
                    else st["category"]
                ),
                "status": str(live_info["status"]) if live_info and live_info.get("status") else "ACTIVE",
                "warehouse_id": wh_id,
                "warehouse_label": warehouse_display_label(wh_id),
                "source_dataset": src,
                "current_stock": round(eff_stock, 2),
                "is_out_of_stock": eff_stock <= 0.0,
                "minimum_quantity": round(float(min_q), 2) if min_q is not None else None,
                "maximum_quantity": round(float(max_q), 2) if max_q is not None else None,
                "safety_stock": round(float(risk.safety_stock), 2),
                "reorder_point": round(float(risk.reorder_point), 2),
                "lead_time_days": int(risk.lead_time_days),
                "days_of_supply": risk.days_of_supply,
                "horizon_days": horizon_days,
                "total_forecast_demand": round(float(risk.total_forecast_demand), 2),
                "avg_daily_forecast": round(float(risk.avg_daily_forecast), 2),
                "peak_daily_forecast": peak_val,
                "peak_forecast_date": peak_date_str,
                "period_inbound_qty": round(float(st["period_inbound"]), 2),
                "period_outbound_qty": round(float(st["period_outbound"]), 2),
                "period_stock_delta": round(float(st["period_inbound"] - st["period_outbound"]), 2),
                "opening_stock": round(float(st["opening_stock"]), 2),
                "risk_level": risk.risk_level,
                "risk_label": RISK_LABELS_VI.get(risk.risk_level, risk.risk_level),
                "recommended_order_qty": round(float(risk.recommended_order_qty), 2),
                "action_code": action_code,
                "recommended_action": rec_action,
                "short_action": short_action,
            }
        )

    # Include any newly added public.products SKU that hasn't been ETL-synced yet when viewing MAIN_WMS
    if selected_warehouse.upper() in ("MAIN_WMS", "ALL") and live_map:
        for sku_id, info in live_map.items():
            if sku_id in seen_live_skus:
                continue
            qty = float(info["quantity_on_hand"])
            min_q = info.get("minimum_quantity")
            max_q = info.get("maximum_quantity")
            safe_q = info.get("safety_stock")
            lead_d = int(info["lead_time_days"]) if info.get("lead_time_days") is not None else 7
            if qty <= 0:
                lvl = "CRITICAL_STOCKOUT"
                rec_qty = float(max(min_q or 0.0, safe_q or 0.0))
            elif (min_q is not None and qty < min_q) or (safe_q is not None and qty < safe_q):
                lvl = "UNDERSTOCK"
                rec_qty = float(max((min_q or 0.0) - qty, (safe_q or 0.0) - qty, 0.0))
            elif max_q is not None and qty > max_q:
                lvl = "OVERSTOCK"
                rec_qty = 0.0
            else:
                lvl = "HEALTHY"
                rec_qty = 0.0
            action_code, rec_action, short_action = build_action_recommendation(lvl, rec_qty)
            items.append(
                {
                    "sku_id": sku_id,
                    "product_name": str(info.get("name") or sku_id),
                    "category": str(info.get("category") or "—"),
                    "status": str(info.get("status") or "ACTIVE"),
                    "warehouse_id": "MAIN_WMS",
                    "warehouse_label": warehouse_display_label("MAIN_WMS"),
                    "source_dataset": "wms_live",
                    "current_stock": round(qty, 2),
                    "is_out_of_stock": qty <= 0.0,
                    "minimum_quantity": round(float(min_q), 2) if min_q is not None else None,
                    "maximum_quantity": round(float(max_q), 2) if max_q is not None else None,
                    "safety_stock": round(float(safe_q or 0.0), 2),
                    "reorder_point": round(float(min_q or safe_q or 0.0), 2),
                    "lead_time_days": lead_d,
                    "days_of_supply": None,
                    "horizon_days": horizon_days,
                    "total_forecast_demand": 0.0,
                    "avg_daily_forecast": 0.0,
                    "peak_daily_forecast": 0.0,
                    "peak_forecast_date": None,
                    "period_inbound_qty": 0.0,
                    "period_outbound_qty": 0.0,
                    "period_stock_delta": 0.0,
                    "opening_stock": round(qty, 2),
                    "risk_level": lvl,
                    "risk_label": RISK_LABELS_VI.get(lvl, lvl),
                    "recommended_order_qty": round(rec_qty, 2),
                    "action_code": action_code,
                    "recommended_action": rec_action,
                    "short_action": short_action,
                }
            )

    # Sort operationally: CRITICAL -> UNDERSTOCK -> OVERSTOCK -> HEALTHY, then DoS ASC, order DESC
    items.sort(
        key=lambda it: (
            RISK_PRIORITY.get(it["risk_level"], 9),
            it["days_of_supply"] if it["days_of_supply"] is not None else 999999.0,
            -it["recommended_order_qty"],
            it["current_stock"],
            it["sku_id"],
        )
    )

    # Aggregate overview, forecast summary & period flow summary
    risk_counts = {
        "CRITICAL_STOCKOUT": 0,
        "UNDERSTOCK": 0,
        "HEALTHY": 0,
        "OVERSTOCK": 0,
    }
    for it in items:
        lvl = it["risk_level"]
        risk_counts[lvl] = risk_counts.get(lvl, 0) + 1

    active_skus = sum(1 for it in items if it["status"] == "ACTIVE")
    out_of_stock_count = sum(1 for it in items if it["current_stock"] <= 0.0)
    total_current_stock = round(sum(it["current_stock"] for it in items), 2)
    import_items = [it for it in items if it["risk_level"] in ("CRITICAL_STOCKOUT", "UNDERSTOCK")]
    overstock_items = [it for it in items if it["risk_level"] == "OVERSTOCK"]
    healthy_items = [it for it in items if it["risk_level"] == "HEALTHY"]

    total_rec_order = round(sum(it["recommended_order_qty"] for it in import_items), 2)
    total_overstock_units = round(sum(it["current_stock"] for it in overstock_items), 2)

    total_fc_demand = round(sum(it["total_forecast_demand"] for it in items), 2)
    avg_daily_total = round(total_fc_demand / horizon_days, 2) if horizon_days > 0 else 0.0
    if daily_totals_by_date:
        peak_day, peak_total_val = max(daily_totals_by_date.items(), key=lambda kv: kv[1])
        fc_dates_sorted = sorted(daily_totals_by_date.keys())
        fc_start_str = fc_dates_sorted[0].isoformat()
        fc_end_str = fc_dates_sorted[-1].isoformat()
        peak_total_rounded = round(float(peak_total_val), 2)
        peak_day_str = peak_day.isoformat()
    else:
        today = date.today()
        fc_start_str = (today + timedelta(days=1)).isoformat()
        fc_end_str = (today + timedelta(days=horizon_days)).isoformat()
        peak_total_rounded = 0.0
        peak_day_str = None

    total_in = round(sum(it["period_inbound_qty"] for it in items), 2)
    total_out = round(sum(it["period_outbound_qty"] for it in items), 2)
    total_open = round(sum(it["opening_stock"] for it in items), 2)

    alerts_list = open_policy_alerts or []
    open_alerts_total = sum(int(a.get("cnt", 0)) for a in alerts_list)

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "system_name": "Smart WH",
        "warehouse_scope": selected_warehouse,
        "warehouse_scope_label": (
            "Tất cả kho" if selected_warehouse.upper() == "ALL" else warehouse_display_label(selected_warehouse)
        ),
        "horizon_days": horizon_days,
        "overview": {
            "total_skus": len(items),
            "active_skus": active_skus,
            "inactive_skus": max(len(items) - active_skus, 0),
            "total_current_stock": total_current_stock,
            "out_of_stock_count": out_of_stock_count,
            "risk_distribution": risk_counts,
            "import_recommended_skus": len(import_items),
            "total_recommended_order_qty": total_rec_order,
            "overstock_hold_skus": len(overstock_items),
            "total_overstock_units": total_overstock_units,
            "healthy_monitor_skus": len(healthy_items),
            "open_policy_alerts_count": open_alerts_total,
            "open_policy_alerts": alerts_list,
        },
        "forecast_summary": {
            "horizon_days": horizon_days,
            "forecast_start_date": fc_start_str,
            "forecast_end_date": fc_end_str,
            "total_forecast_demand": total_fc_demand,
            "avg_daily_demand": avg_daily_total,
            "peak_daily_demand": peak_total_rounded,
            "peak_demand_date": peak_day_str,
        },
        "flow_summary": {
            "period_days": horizon_days,
            "inbound_qty": total_in,
            "outbound_qty": total_out,
            "net_stock_change": round(total_in - total_out, 2),
            "opening_stock": total_open,
            "closing_stock": total_current_stock,
            "live_transactions_period": live_tx_period,
        },
        "available_warehouses": available_warehouses or [
            {
                "warehouse_id": "MAIN_WMS",
                "label": warehouse_display_label("MAIN_WMS"),
                "source_dataset": "wms_live",
                "sku_count": len(items),
            }
        ],
        "total_items": len(items),
        "items": items,
    }


def apply_report_filters(
    report: dict[str, Any],
    *,
    risk_level: str | None = None,
    stock_status: str | None = None,
    search: str | None = None,
) -> dict[str, Any]:
    """Filter report items without mutating cached base report and without cutting rows."""
    items = list(report.get("items", []))
    if risk_level:
        lvl = risk_level.upper()
        items = [it for it in items if it["risk_level"] == lvl]

    if stock_status:
        st = stock_status.upper()
        if st == "OUT_OF_STOCK":
            items = [it for it in items if it["current_stock"] <= 0.0]
        elif st == "LOW_STOCK":
            items = [
                it
                for it in items
                if it["current_stock"] <= 0.0
                or it["risk_level"] in ("CRITICAL_STOCKOUT", "UNDERSTOCK")
            ]
        elif st == "OVERSTOCK":
            items = [it for it in items if it["risk_level"] == "OVERSTOCK"]
        elif st == "HEALTHY":
            items = [it for it in items if it["risk_level"] == "HEALTHY"]

    if search and search.strip():
        kw = search.strip().lower()
        items = [
            it
            for it in items
            if kw in str(it["sku_id"]).lower()
            or kw in str(it.get("product_name", "")).lower()
            or kw in str(it.get("category", "")).lower()
        ]

    filtered_import = [it for it in items if it["risk_level"] in ("CRITICAL_STOCKOUT", "UNDERSTOCK")]
    filtered_overstock = [it for it in items if it["risk_level"] == "OVERSTOCK"]

    result = dict(report)
    result["applied_filters"] = {
        "warehouse_id": report.get("warehouse_scope"),
        "horizon_days": report.get("horizon_days"),
        "risk_level": risk_level or "",
        "stock_status": stock_status or "",
        "search": search.strip() if search else "",
    }
    result["filtered_summary"] = {
        "matched_skus": len(items),
        "matched_current_stock": round(sum(it["current_stock"] for it in items), 2),
        "matched_out_of_stock": sum(1 for it in items if it["current_stock"] <= 0.0),
        "matched_forecast_demand": round(sum(it["total_forecast_demand"] for it in items), 2),
        "matched_recommended_order_qty": round(sum(it["recommended_order_qty"] for it in filtered_import), 2),
        "matched_import_skus": len(filtered_import),
        "matched_overstock_skus": len(filtered_overstock),
    }
    result["items"] = items
    result["total_items"] = len(items)
    return result


def _aggregate_live_tx_period(
    daily_tx_rows: list[dict[str, Any]], horizon_days: int
) -> dict[str, Any] | None:
    if not daily_tx_rows:
        return None
    max_d = max(r["tx_date"] for r in daily_tx_rows)
    start_d = max_d - timedelta(days=int(horizon_days) - 1)
    tx_cnt = 0
    in_qty = 0
    out_qty = 0
    for r in daily_tx_rows:
        if start_d <= r["tx_date"] <= max_d:
            tx_cnt += int(r["tx_count"])
            in_qty += int(r["inbound_qty"])
            out_qty += int(r["outbound_qty"])
    return {
        "start_date": start_d.isoformat(),
        "end_date": max_d.isoformat(),
        "tx_count": tx_cnt,
        "inbound_qty": in_qty,
        "outbound_qty": out_qty,
        "net_change": in_qty - out_qty,
    }


def _load_warehouse_snapshot(
    *,
    engine: Engine,
    schema: str,
    selected_wh: str,
    min_history_days: int,
    refresh: bool = False,
) -> dict[str, Any]:
    """Fetch & cache warehouse history + live public snapshot so horizon changes need 0 DB queries."""
    wh_key = selected_wh.upper()
    required_window = max(_SNAPSHOT_HISTORY_DAYS, int(min_history_days))

    if not refresh:
        with _CACHE_LOCK:
            cached = _SNAPSHOT_CACHE.get(wh_key)
            if (
                cached
                and (time.monotonic() - cached[0]) < _CACHE_TTL_SECONDS
                and cached[1].get("history_window", 0) >= required_window
            ):
                return cached[1]

    wh_clause = ""
    params: dict[str, Any] = {"hist_window": required_window}
    if wh_key != "ALL":
        wh_clause = "WHERE warehouse_id = :wh"
        params["wh"] = selected_wh

    with engine.connect() as conn:
        wh_rows = conn.execute(
            text(
                f"""
                SELECT warehouse_id, source_dataset, COUNT(DISTINCT sku_id) AS sku_count
                FROM "{schema}".inventory_daily_demand
                GROUP BY warehouse_id, source_dataset
                ORDER BY
                    CASE WHEN source_dataset = 'wms_live' THEN 0 ELSE 1 END,
                    warehouse_id ASC
                """
            )
        ).mappings().all()

        available_warehouses = [
            {
                "warehouse_id": str(r["warehouse_id"]),
                "label": warehouse_display_label(str(r["warehouse_id"])),
                "source_dataset": str(r["source_dataset"]),
                "sku_count": int(r["sku_count"]),
            }
            for r in wh_rows
        ]

        recent_df = pd.read_sql(
            text(
                f"""
                WITH ranked AS (
                    SELECT source_dataset, warehouse_id, sku_id, date,
                           inbound_qty, outbound_qty, closing_stock, category,
                           ROW_NUMBER() OVER (
                               PARTITION BY source_dataset, warehouse_id, sku_id
                               ORDER BY date DESC
                           ) AS rn
                    FROM "{schema}".inventory_daily_demand
                    {wh_clause}
                )
                SELECT source_dataset, warehouse_id, sku_id, date,
                       inbound_qty, outbound_qty, closing_stock, category
                FROM ranked
                WHERE rn <= :hist_window
                ORDER BY source_dataset, warehouse_id, sku_id, date
                """
            ),
            conn,
            params=params,
        )

        live_products_map: dict[str, dict[str, Any]] = {}
        open_policy_alerts: list[dict[str, Any]] = []
        daily_tx_rows: list[dict[str, Any]] = []

        try:
            prod_rows = conn.execute(
                text(
                    """
                    SELECT p.sku, p.name, p.status,
                           c.name AS category,
                           COALESCE(ib.quantity_on_hand, 0) AS quantity_on_hand,
                           ip.minimum_quantity,
                           ip.maximum_quantity,
                           ip.safety_stock,
                           ip.lead_time_days
                    FROM public.products p
                    LEFT JOIN public.categories c ON c.id = p.category_id
                    LEFT JOIN public.inventory_balances ib ON ib.product_id = p.id
                    LEFT JOIN public.inventory_policies ip ON ip.product_id = p.id
                    ORDER BY p.sku ASC
                    """
                )
            ).mappings().all()
            for r in prod_rows:
                live_products_map[str(r["sku"])] = {
                    "sku": str(r["sku"]),
                    "name": str(r["name"]),
                    "status": str(r["status"]),
                    "category": str(r["category"]) if r["category"] else "—",
                    "quantity_on_hand": float(r["quantity_on_hand"] or 0.0),
                    "minimum_quantity": float(r["minimum_quantity"]) if r["minimum_quantity"] is not None else None,
                    "maximum_quantity": float(r["maximum_quantity"]) if r["maximum_quantity"] is not None else None,
                    "safety_stock": float(r["safety_stock"]) if r["safety_stock"] is not None else None,
                    "lead_time_days": int(r["lead_time_days"]) if r["lead_time_days"] is not None else None,
                }

            alert_rows = conn.execute(
                text(
                    """
                    SELECT alert_type, status, COUNT(*) AS cnt
                    FROM public.inventory_alerts
                    WHERE status IN ('NEW', 'ACKNOWLEDGED')
                    GROUP BY alert_type, status
                    """
                )
            ).mappings().all()
            open_policy_alerts = [
                {"alert_type": str(r["alert_type"]), "status": str(r["status"]), "cnt": int(r["cnt"])}
                for r in alert_rows
            ]

            tx_daily = conn.execute(
                text(
                    """
                    SELECT
                        created_at::date AS tx_date,
                        COUNT(*) AS tx_count,
                        COALESCE(SUM(CASE WHEN quantity_delta > 0 THEN quantity_delta ELSE 0 END), 0) AS inbound_qty,
                        COALESCE(SUM(CASE WHEN quantity_delta < 0 THEN ABS(quantity_delta) ELSE 0 END), 0) AS outbound_qty
                    FROM public.inventory_transactions
                    WHERE created_at::date >= (
                        SELECT COALESCE(MAX(created_at)::date, CURRENT_DATE) - INTERVAL '365 days'
                        FROM public.inventory_transactions
                    )
                    GROUP BY created_at::date
                    """
                )
            ).mappings().all()
            daily_tx_rows = [
                {
                    "tx_date": r["tx_date"],
                    "tx_count": int(r["tx_count"] or 0),
                    "inbound_qty": int(r["inbound_qty"] or 0),
                    "outbound_qty": int(r["outbound_qty"] or 0),
                }
                for r in tx_daily
                if r["tx_date"] is not None
            ]
        except Exception:
            pass

    snapshot = {
        "history_window": required_window,
        "available_warehouses": available_warehouses,
        "recent_df": recent_df,
        "live_products_map": live_products_map,
        "open_policy_alerts": open_policy_alerts,
        "daily_tx_rows": daily_tx_rows,
    }
    with _CACHE_LOCK:
        _SNAPSHOT_CACHE[wh_key] = (time.monotonic(), snapshot)
    return snapshot


def generate_operational_inventory_report(
    *,
    engine: Engine,
    schema: str,
    artifacts_dir: Path,
    horizon_days: int = 14,
    warehouse_id: str | None = None,
    risk_level: str | None = None,
    stock_status: str | None = None,
    search: str | None = None,
    refresh: bool = False,
) -> dict[str, Any]:
    """Load cached DB snapshot + live operational state and build fast filtered Smart WH report."""
    selected_wh = (warehouse_id or "MAIN_WMS").strip()
    cache_key = (selected_wh.upper(), int(horizon_days))

    if refresh:
        clear_report_cache(selected_wh)
    else:
        with _CACHE_LOCK:
            cached = _REPORT_CACHE.get(cache_key)
            if cached and (time.monotonic() - cached[0]) < _CACHE_TTL_SECONDS:
                return apply_report_filters(
                    cached[1],
                    risk_level=risk_level,
                    stock_status=stock_status,
                    search=search,
                )

    bundle = load_model_bundle(artifacts_dir, model_name="champion")
    snapshot = _load_warehouse_snapshot(
        engine=engine,
        schema=schema,
        selected_wh=selected_wh,
        min_history_days=max(60, int(horizon_days)),
        refresh=refresh,
    )

    live_tx_period = _aggregate_live_tx_period(snapshot["daily_tx_rows"], int(horizon_days))

    base_report = build_report_from_frames(
        bundle=bundle,
        recent_df=snapshot["recent_df"],
        horizon_days=int(horizon_days),
        live_products_map=snapshot["live_products_map"],
        open_policy_alerts=snapshot["open_policy_alerts"],
        live_tx_period=live_tx_period,
        available_warehouses=snapshot["available_warehouses"],
        selected_warehouse=selected_wh,
    )

    with _CACHE_LOCK:
        _REPORT_CACHE[cache_key] = (time.monotonic(), base_report)

    return apply_report_filters(
        base_report,
        risk_level=risk_level,
        stock_status=stock_status,
        search=search,
    )
