"""Read-only SQL repository bridging wms_ml analytics tables and public live WMS tables."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy import text
from sqlalchemy.engine import Engine


class WmsRepository:
    """Parameterized query layer for both wms_ml and public operational WMS data."""

    def __init__(self, engine: Engine, schema: str = "wms_ml", artifacts_dir: Path | None = None):
        self.engine = engine
        self.schema = schema
        self.artifacts_dir = artifacts_dir

    def check_connection(self) -> bool:
        with self.engine.connect() as conn:
            return conn.execute(text("SELECT 1")).scalar() == 1

    def get_catalog(self, source_dataset: str | None = None) -> dict[str, Any]:
        where = "WHERE source_dataset = :src" if source_dataset else ""
        params = {"src": source_dataset} if source_dataset else {}
        with self.engine.connect() as conn:
            series_rows = conn.execute(
                text(
                    f"""
                    SELECT source_dataset, warehouse_id, sku_id,
                           MAX(category) AS category,
                           MIN(date) AS min_date,
                           MAX(date) AS max_date,
                           COUNT(*) AS days_count
                    FROM "{self.schema}".inventory_daily_demand
                    {where}
                    GROUP BY source_dataset, warehouse_id, sku_id
                    ORDER BY source_dataset, warehouse_id, sku_id
                    """
                ),
                params,
            ).mappings().all()

        sources = sorted({r["source_dataset"] for r in series_rows})
        warehouses = sorted({r["warehouse_id"] for r in series_rows})
        skus = sorted({r["sku_id"] for r in series_rows})
        categories = sorted({r["category"] for r in series_rows if r["category"]})

        return {
            "total_series": len(series_rows),
            "sources": sources,
            "warehouses": warehouses,
            "skus": skus,
            "categories": categories,
            "series": [
                {
                    "source_dataset": r["source_dataset"],
                    "warehouse_id": r["warehouse_id"],
                    "sku_id": r["sku_id"],
                    "category": r["category"],
                    "min_date": str(r["min_date"]),
                    "max_date": str(r["max_date"]),
                    "days_count": int(r["days_count"]),
                }
                for r in series_rows
            ],
        }

    def get_series_history(
        self,
        sku_id: str,
        warehouse_id: str,
        source_dataset: str | None = None,
        limit_days: int = 120,
    ) -> pd.DataFrame:
        sql = f"""
            SELECT date, sku_id, warehouse_id, inbound_qty, outbound_qty,
                   closing_stock, source_dataset, category, is_promotion
            FROM "{self.schema}".inventory_daily_demand
            WHERE sku_id = :sku_id AND warehouse_id = :warehouse_id
        """
        params: dict[str, Any] = {"sku_id": sku_id, "warehouse_id": warehouse_id, "limit_days": limit_days}
        if source_dataset:
            sql += " AND source_dataset = :source_dataset"
            params["source_dataset"] = source_dataset
        sql += " ORDER BY date DESC LIMIT :limit_days"

        with self.engine.connect() as conn:
            df = pd.read_sql(text(sql), conn, params=params)
        if not df.empty:
            df = df.sort_values("date").reset_index(drop=True)
        return df

    def find_series_for_sku(self, sku_id: str) -> list[dict[str, Any]]:
        with self.engine.connect() as conn:
            rows = conn.execute(
                text(
                    f"""
                    SELECT DISTINCT source_dataset, warehouse_id, sku_id, category
                    FROM "{self.schema}".inventory_daily_demand
                    WHERE LOWER(sku_id) = LOWER(:sku_id)
                    ORDER BY warehouse_id
                    """
                ),
                {"sku_id": sku_id},
            ).mappings().all()
        return [dict(r) for r in rows]

    def get_model_runs(self, limit: int = 10) -> dict[str, Any]:
        runs: list[dict[str, Any]] = []
        with self.engine.connect() as conn:
            rows = conn.execute(
                text(
                    f"""
                    SELECT run_id, model_name, is_champion, training_start, training_end,
                           validation_start, validation_end, train_rows, val_rows,
                           mae, rmse, mape, wmape, status, artifact_path, created_at
                    FROM "{self.schema}".model_runs
                    ORDER BY created_at DESC
                    LIMIT :limit
                    """
                ),
                {"limit": limit},
            ).mappings().all()
            for r in rows:
                runs.append(
                    {
                        "run_id": r["run_id"],
                        "model_name": r["model_name"],
                        "is_champion": bool(r["is_champion"]),
                        "training_start": str(r["training_start"]) if r["training_start"] else None,
                        "training_end": str(r["training_end"]) if r["training_end"] else None,
                        "validation_start": str(r["validation_start"]) if r["validation_start"] else None,
                        "validation_end": str(r["validation_end"]) if r["validation_end"] else None,
                        "train_rows": int(r["train_rows"]),
                        "val_rows": int(r["val_rows"]),
                        "mae": r["mae"],
                        "rmse": r["rmse"],
                        "mape": r["mape"],
                        "wmape": r["wmape"],
                        "status": r["status"],
                        "created_at": str(r["created_at"]),
                    }
                )

        local_metrics = None
        if self.artifacts_dir and (self.artifacts_dir / "metrics.json").is_file():
            local_metrics = json.loads((self.artifacts_dir / "metrics.json").read_text(encoding="utf-8"))

        champion = next((r for r in runs if r["is_champion"]), runs[0] if runs else None)
        return {
            "champion": champion,
            "runs": runs,
            "comparison_summary": local_metrics,
        }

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
        # Always pull from the latest run_id in inventory_risk_alerts
        with self.engine.connect() as conn:
            latest_run_id = conn.execute(
                text(
                    f"""
                    SELECT run_id
                    FROM "{self.schema}".inventory_risk_alerts
                    ORDER BY evaluated_at DESC
                    LIMIT 1
                    """
                )
            ).scalar()

            if not latest_run_id:
                return {"run_id": None, "total": 0, "summary": {}, "items": []}

            conditions = ["run_id = :run_id"]
            params: dict[str, Any] = {"run_id": latest_run_id}
            if risk_level:
                conditions.append("risk_level = :risk_level")
                params["risk_level"] = risk_level
            if risk_levels:
                level_placeholders = []
                for idx, lvl in enumerate(risk_levels):
                    key = f"rl_{idx}"
                    level_placeholders.append(f":{key}")
                    params[key] = lvl
                if min_recommended_order is not None:
                    conditions.append(
                        f"(risk_level IN ({', '.join(level_placeholders)}) OR recommended_order_qty >= :min_order)"
                    )
                    params["min_order"] = float(min_recommended_order)
                else:
                    conditions.append(f"risk_level IN ({', '.join(level_placeholders)})")
            elif min_recommended_order is not None:
                conditions.append("recommended_order_qty >= :min_order")
                params["min_order"] = float(min_recommended_order)

            if min_avg_daily_forecast is not None:
                conditions.append("avg_daily_forecast >= :min_avg_fc")
                params["min_avg_fc"] = float(min_avg_daily_forecast)
            if warehouse_id:
                conditions.append("warehouse_id = :warehouse_id")
                params["warehouse_id"] = warehouse_id
            if sku_id:
                conditions.append("LOWER(sku_id) LIKE LOWER(:sku_like)")
                params["sku_like"] = f"%{sku_id}%"
            if source_dataset:
                conditions.append("source_dataset = :source_dataset")
                params["source_dataset"] = source_dataset
            if horizon_days is not None:
                conditions.append("horizon_days = :horizon_days")
                params["horizon_days"] = horizon_days

            where_clause = " AND ".join(conditions)

            summary_rows = conn.execute(
                text(
                    f"""
                    SELECT risk_level, COUNT(*) AS cnt,
                           COALESCE(SUM(recommended_order_qty), 0) AS total_order_qty
                    FROM "{self.schema}".inventory_risk_alerts
                    WHERE {where_clause}
                    GROUP BY risk_level
                    """
                ),
                params,
            ).mappings().all()

            total = sum(int(r["cnt"]) for r in summary_rows)
            summary = {
                r["risk_level"]: {
                    "count": int(r["cnt"]),
                    "total_recommended_order_qty": round(float(r["total_order_qty"]), 2),
                }
                for r in summary_rows
            }

            if sort_by == "demand_desc":
                order_clause = "total_forecast_demand DESC, avg_daily_forecast DESC, sku_id ASC"
            elif sort_by == "order_desc":
                order_clause = "recommended_order_qty DESC, COALESCE(days_of_supply, 999999) ASC, sku_id ASC"
            elif sort_by == "overstock_desc":
                order_clause = "COALESCE(days_of_supply, 999999) DESC, current_stock DESC, sku_id ASC"
            elif sort_by == "shortage_asc":
                order_clause = """
                    CASE risk_level
                        WHEN 'CRITICAL_STOCKOUT' THEN 1
                        WHEN 'UNDERSTOCK' THEN 2
                        ELSE 3
                    END,
                    current_stock ASC,
                    COALESCE(days_of_supply, 999999) ASC,
                    recommended_order_qty DESC,
                    sku_id ASC
                """
            else:
                order_clause = """
                    CASE risk_level
                        WHEN 'CRITICAL_STOCKOUT' THEN 1
                        WHEN 'UNDERSTOCK' THEN 2
                        WHEN 'OVERSTOCK' THEN 3
                        ELSE 4
                    END,
                    COALESCE(days_of_supply, 999999) ASC,
                    recommended_order_qty DESC
                """

            # When deduplicating by SKU or sampling randomly, fetch a broader pool first
            if randomize or distinct_sku:
                fetch_limit = max(1000, int(limit) * 2)
                fetch_offset = 0
            else:
                fetch_limit = limit
                fetch_offset = offset

            params["fetch_limit"] = fetch_limit
            params["fetch_offset"] = fetch_offset

            rows = conn.execute(
                text(
                    f"""
                    SELECT sku_id, warehouse_id, source_dataset, horizon_days,
                           current_stock, avg_daily_forecast, total_forecast_demand,
                           demand_std, lead_time_days, safety_stock, reorder_point,
                           days_of_supply, risk_level, recommended_order_qty,
                           message, evaluated_at
                    FROM "{self.schema}".inventory_risk_alerts
                    WHERE {where_clause}
                    ORDER BY {order_clause}
                    LIMIT :fetch_limit OFFSET :fetch_offset
                    """
                ),
                params,
            ).mappings().all()

        formatted = [
            {
                "sku_id": r["sku_id"],
                "warehouse_id": r["warehouse_id"],
                "source_dataset": r["source_dataset"],
                "horizon_days": int(r["horizon_days"]),
                "current_stock": round(float(r["current_stock"]), 2),
                "avg_daily_forecast": round(float(r["avg_daily_forecast"]), 2),
                "total_forecast_demand": round(float(r["total_forecast_demand"]), 2),
                "demand_std": round(float(r["demand_std"]), 2),
                "lead_time_days": int(r["lead_time_days"]),
                "safety_stock": round(float(r["safety_stock"]), 2),
                "reorder_point": round(float(r["reorder_point"]), 2),
                "days_of_supply": float(r["days_of_supply"]) if r["days_of_supply"] is not None else None,
                "risk_level": r["risk_level"],
                "recommended_order_qty": round(float(r["recommended_order_qty"]), 2),
                "message": r["message"],
                "evaluated_at": str(r["evaluated_at"]),
            }
            for r in rows
        ]

        if distinct_sku:
            seen_skus: set[str] = set()
            deduped = []
            for item in formatted:
                if item["sku_id"] not in seen_skus:
                    seen_skus.add(item["sku_id"])
                    deduped.append(item)
            formatted = deduped
            total = len(formatted)

        if randomize:
            pool = formatted
            # For high-demand random queries, sample from the upper half / high-demand tier
            if sort_by == "demand_desc" and len(pool) > max(limit * 2, 40):
                pool = pool[: max(limit * 3, 60)]
            if len(pool) > limit:
                formatted = random.sample(pool, limit)
            else:
                formatted = list(pool)
                random.shuffle(formatted)
        elif distinct_sku:
            formatted = formatted[offset : offset + limit]

        return {
            "run_id": latest_run_id,
            "total": total,
            "summary": summary,
            "items": formatted,
        }

    def get_risk_items_for_context(
        self, context_skus: list[dict[str, str]]
    ) -> list[dict[str, Any]]:
        """Fetch latest risk/forecast records preserving the exact order of `context_skus`."""
        if not context_skus:
            return []

        sku_ids = [str(item.get("sku_id", "")).strip() for item in context_skus if item.get("sku_id")]
        if not sku_ids:
            return []

        with self.engine.connect() as conn:
            latest_run_id = conn.execute(
                text(
                    f"""
                    SELECT run_id
                    FROM "{self.schema}".inventory_risk_alerts
                    ORDER BY evaluated_at DESC
                    LIMIT 1
                    """
                )
            ).scalar()
            if not latest_run_id:
                return []

            placeholders = ", ".join(f":s_{i}" for i in range(len(sku_ids)))
            params: dict[str, Any] = {"run_id": latest_run_id}
            for i, s in enumerate(sku_ids):
                params[f"s_{i}"] = s.lower()

            rows = conn.execute(
                text(
                    f"""
                    SELECT sku_id, warehouse_id, source_dataset, horizon_days,
                           current_stock, avg_daily_forecast, total_forecast_demand,
                           demand_std, lead_time_days, safety_stock, reorder_point,
                           days_of_supply, risk_level, recommended_order_qty,
                           message, evaluated_at
                    FROM "{self.schema}".inventory_risk_alerts
                    WHERE run_id = :run_id
                      AND LOWER(sku_id) IN ({placeholders})
                    """
                ),
                params,
            ).mappings().all()

        by_pair: dict[tuple[str, str], dict[str, Any]] = {}
        by_sku: dict[str, dict[str, Any]] = {}
        for r in rows:
            rec = {
                "sku_id": str(r["sku_id"]),
                "warehouse_id": str(r["warehouse_id"]),
                "source_dataset": str(r["source_dataset"]),
                "horizon_days": int(r["horizon_days"]),
                "current_stock": round(float(r["current_stock"]), 2),
                "avg_daily_forecast": round(float(r["avg_daily_forecast"]), 2),
                "total_forecast_demand": round(float(r["total_forecast_demand"]), 2),
                "demand_std": round(float(r["demand_std"]), 2),
                "lead_time_days": int(r["lead_time_days"]),
                "safety_stock": round(float(r["safety_stock"]), 2),
                "reorder_point": round(float(r["reorder_point"]), 2),
                "days_of_supply": float(r["days_of_supply"]) if r["days_of_supply"] is not None else None,
                "risk_level": str(r["risk_level"]),
                "recommended_order_qty": round(float(r["recommended_order_qty"]), 2),
                "message": str(r["message"]),
                "evaluated_at": str(r["evaluated_at"]),
            }
            by_pair[(rec["sku_id"].lower(), rec["warehouse_id"].lower())] = rec
            # Prefer wms_live when warehouse_id wasn't specified
            existing = by_sku.get(rec["sku_id"].lower())
            if existing is None or (rec["source_dataset"] == "wms_live" and existing["source_dataset"] != "wms_live"):
                by_sku[rec["sku_id"].lower()] = rec

        ordered: list[dict[str, Any]] = []
        seen: set[tuple[str, str]] = set()
        for ctx in context_skus:
            s_key = str(ctx.get("sku_id", "")).strip().lower()
            w_key = str(ctx.get("warehouse_id", "")).strip().lower()
            if not s_key:
                continue
            hit = by_pair.get((s_key, w_key)) if w_key else None
            if hit is None:
                hit = by_sku.get(s_key)
            if hit is not None:
                pair = (hit["sku_id"], hit["warehouse_id"])
                if pair not in seen:
                    seen.add(pair)
                    ordered.append(hit)
        return ordered

    def get_ml_flow_summary(self, warehouse_id: str | None = None, sku_id: str | None = None) -> dict[str, Any]:
        """Aggregate recent 30-day inbound/outbound/stock totals from wms_ml.inventory_daily_demand."""
        conditions = []
        params: dict[str, Any] = {}
        if warehouse_id:
            conditions.append("warehouse_id = :warehouse_id")
            params["warehouse_id"] = warehouse_id
        if sku_id:
            conditions.append("LOWER(sku_id) = LOWER(:sku_id)")
            params["sku_id"] = sku_id
        where_sql = f"WHERE {' AND '.join(conditions)}" if conditions else ""

        with self.engine.connect() as conn:
            row = conn.execute(
                text(
                    f"""
                    WITH per_series AS (
                        SELECT source_dataset, warehouse_id, sku_id, date,
                               inbound_qty, outbound_qty, closing_stock,
                               ROW_NUMBER() OVER (
                                   PARTITION BY source_dataset, warehouse_id, sku_id
                                   ORDER BY date DESC
                               ) AS rn
                        FROM "{self.schema}".inventory_daily_demand
                        {where_sql}
                    )
                    SELECT
                        COUNT(DISTINCT (source_dataset, warehouse_id, sku_id)) AS series_count,
                        COALESCE(SUM(CASE WHEN rn <= 30 THEN inbound_qty ELSE 0 END), 0) AS inbound_30d,
                        COALESCE(SUM(CASE WHEN rn <= 30 THEN outbound_qty ELSE 0 END), 0) AS outbound_30d,
                        COALESCE(SUM(CASE WHEN rn = 1 THEN closing_stock ELSE 0 END), 0) AS latest_closing_stock
                    FROM per_series
                    WHERE rn <= 30
                    """
                ),
                params,
            ).mappings().one()

        return {
            "series_count": int(row["series_count"] or 0),
            "inbound_30d": round(float(row["inbound_30d"] or 0.0), 2),
            "outbound_30d": round(float(row["outbound_30d"] or 0.0), 2),
            "latest_closing_stock": round(float(row["latest_closing_stock"] or 0.0), 2),
        }

    def list_live_products_with_risk(
        self,
        only_at_risk: bool = False,
        limit: int | None = None,
    ) -> dict[str, Any]:
        """Return full live operational product inventory joined with policies and latest ML risk."""
        try:
            with self.engine.connect() as conn:
                rows = conn.execute(
                    text(
                        f"""
                        WITH latest_run AS (
                            SELECT run_id
                            FROM "{self.schema}".inventory_risk_alerts
                            ORDER BY evaluated_at DESC
                            LIMIT 1
                        )
                        SELECT
                            p.sku,
                            p.name,
                            c.name AS category,
                            p.status,
                            COALESCE(ib.quantity_on_hand, 0) AS quantity_on_hand,
                            ip.minimum_quantity,
                            ip.maximum_quantity,
                            ip.safety_stock,
                            ip.lead_time_days,
                            ra.risk_level,
                            ra.days_of_supply,
                            COALESCE(ra.recommended_order_qty, 0) AS recommended_order_qty
                        FROM public.products p
                        LEFT JOIN public.categories c ON c.id = p.category_id
                        LEFT JOIN public.inventory_balances ib ON ib.product_id = p.id
                        LEFT JOIN public.inventory_policies ip ON ip.product_id = p.id
                        LEFT JOIN "{self.schema}".inventory_risk_alerts ra
                            ON ra.sku_id = p.sku
                           AND ra.source_dataset = 'wms_live'
                           AND ra.run_id = (SELECT run_id FROM latest_run)
                        ORDER BY COALESCE(ib.quantity_on_hand, 0) ASC, p.sku ASC
                        """
                    )
                ).mappings().all()

            all_items = []
            for r in rows:
                qty = int(r["quantity_on_hand"] or 0)
                min_q = int(r["minimum_quantity"]) if r["minimum_quantity"] is not None else None
                max_q = int(r["maximum_quantity"]) if r["maximum_quantity"] is not None else None
                safe_q = int(r["safety_stock"]) if r["safety_stock"] is not None else None
                risk_lvl = r["risk_level"]
                if not risk_lvl:
                    if qty <= 0:
                        risk_lvl = "CRITICAL_STOCKOUT"
                    elif (min_q is not None and qty < min_q) or (safe_q is not None and qty < safe_q):
                        risk_lvl = "UNDERSTOCK"
                    elif max_q is not None and qty > max_q:
                        risk_lvl = "OVERSTOCK"
                    else:
                        risk_lvl = "HEALTHY"

                is_at_risk = (
                    qty <= 0
                    or (min_q is not None and qty < min_q)
                    or (safe_q is not None and qty < safe_q)
                    or risk_lvl in ("CRITICAL_STOCKOUT", "UNDERSTOCK")
                )
                all_items.append(
                    {
                        "sku": str(r["sku"]),
                        "name": str(r["name"]),
                        "category": str(r["category"]) if r["category"] else "—",
                        "status": str(r["status"]),
                        "quantity_on_hand": qty,
                        "minimum_quantity": min_q,
                        "maximum_quantity": max_q,
                        "safety_stock": safe_q,
                        "lead_time_days": int(r["lead_time_days"]) if r["lead_time_days"] is not None else None,
                        "risk_level": str(risk_lvl),
                        "days_of_supply": float(r["days_of_supply"]) if r["days_of_supply"] is not None else None,
                        "recommended_order_qty": round(float(r["recommended_order_qty"] or 0.0), 2),
                        "is_at_risk": is_at_risk,
                    }
                )

            total_products = len(all_items)
            active_products = sum(1 for it in all_items if it["status"] == "ACTIVE")
            total_stock_units = sum(it["quantity_on_hand"] for it in all_items)
            out_of_stock_products = sum(1 for it in all_items if it["quantity_on_hand"] <= 0)
            at_risk_items = [it for it in all_items if it["is_at_risk"]]

            selected = at_risk_items if only_at_risk else all_items
            if limit is not None:
                selected = selected[:limit]

            return {
                "available": True,
                "total_products": total_products,
                "active_products": active_products,
                "inactive_products": total_products - active_products,
                "total_stock_units": total_stock_units,
                "out_of_stock_products": out_of_stock_products,
                "at_risk_count": len(at_risk_items),
                "returned_count": len(selected),
                "items": selected,
            }
        except Exception:
            return {"available": False, "items": []}

    def get_live_wms_summary(self) -> dict[str, Any]:
        """Read-only operational summary from public Smart WMS tables (gracefully empty if unavailable)."""
        try:
            with self.engine.connect() as conn:
                prod_stats = conn.execute(
                    text(
                        """
                        SELECT
                            COUNT(*) AS total_products,
                            SUM(CASE WHEN p.status = 'ACTIVE' THEN 1 ELSE 0 END) AS active_products,
                            COALESCE(SUM(ib.quantity_on_hand), 0) AS total_stock_units,
                            SUM(CASE WHEN COALESCE(ib.quantity_on_hand, 0) <= 0 THEN 1 ELSE 0 END) AS out_of_stock_products
                        FROM public.products p
                        LEFT JOIN public.inventory_balances ib ON ib.product_id = p.id
                        """
                    )
                ).mappings().one()

                low_stock_rows = conn.execute(
                    text(
                        """
                        SELECT p.sku, p.name, ib.quantity_on_hand,
                               ip.minimum_quantity, ip.safety_stock, ip.lead_time_days
                        FROM public.products p
                        JOIN public.inventory_balances ib ON ib.product_id = p.id
                        LEFT JOIN public.inventory_policies ip ON ip.product_id = p.id
                        WHERE p.status = 'ACTIVE'
                        ORDER BY ib.quantity_on_hand ASC
                        LIMIT 8
                        """
                    )
                ).mappings().all()

                open_alerts = conn.execute(
                    text(
                        """
                        SELECT alert_type, status, COUNT(*) AS cnt
                        FROM public.inventory_alerts
                        WHERE status IN ('NEW', 'ACKNOWLEDGED')
                        GROUP BY alert_type, status
                        """
                    )
                ).mappings().all()

                tx_summary = conn.execute(
                    text(
                        """
                        SELECT
                            COUNT(*) AS total_transactions,
                            COALESCE(SUM(CASE WHEN quantity_delta > 0 THEN quantity_delta ELSE 0 END), 0) AS total_inbound,
                            COALESCE(SUM(CASE WHEN quantity_delta < 0 THEN ABS(quantity_delta) ELSE 0 END), 0) AS total_outbound
                        FROM public.inventory_transactions
                        """
                    )
                ).mappings().one()

            return {
                "available": True,
                "total_products": int(prod_stats["total_products"] or 0),
                "active_products": int(prod_stats["active_products"] or 0),
                "total_stock_units": int(prod_stats["total_stock_units"] or 0),
                "out_of_stock_products": int(prod_stats["out_of_stock_products"] or 0),
                "open_alerts": [dict(r) for r in open_alerts],
                "transactions": {
                    "total_count": int(tx_summary["total_transactions"] or 0),
                    "total_inbound": int(tx_summary["total_inbound"] or 0),
                    "total_outbound": int(tx_summary["total_outbound"] or 0),
                },
                "lowest_stock_products": [
                    {
                        "sku": r["sku"],
                        "name": r["name"],
                        "quantity_on_hand": int(r["quantity_on_hand"]),
                        "minimum_quantity": int(r["minimum_quantity"]) if r["minimum_quantity"] is not None else None,
                        "safety_stock": int(r["safety_stock"]) if r["safety_stock"] is not None else None,
                        "lead_time_days": int(r["lead_time_days"]) if r["lead_time_days"] is not None else None,
                    }
                    for r in low_stock_rows
                ],
            }
        except Exception:
            return {"available": False}

    def get_live_policy_for_sku(self, sku_id: str) -> dict[str, Any] | None:
        """Fetch real operational stock balance & inventory policy for a live SKU."""
        try:
            with self.engine.connect() as conn:
                row = conn.execute(
                    text(
                        """
                        SELECT p.sku, p.name,
                               COALESCE(ib.quantity_on_hand, 0) AS quantity_on_hand,
                               ip.minimum_quantity, ip.maximum_quantity,
                               ip.safety_stock, ip.lead_time_days
                        FROM public.products p
                        LEFT JOIN public.inventory_balances ib ON ib.product_id = p.id
                        LEFT JOIN public.inventory_policies ip ON ip.product_id = p.id
                        WHERE LOWER(p.sku) = LOWER(:sku_id)
                        LIMIT 1
                        """
                    ),
                    {"sku_id": sku_id},
                ).mappings().first()
            if not row:
                return None
            return {
                "sku": str(row["sku"]),
                "name": str(row["name"]),
                "quantity_on_hand": float(row["quantity_on_hand"]),
                "minimum_quantity": float(row["minimum_quantity"]) if row["minimum_quantity"] is not None else None,
                "maximum_quantity": float(row["maximum_quantity"]) if row["maximum_quantity"] is not None else None,
                "safety_stock": float(row["safety_stock"]) if row["safety_stock"] is not None else None,
                "lead_time_days": int(row["lead_time_days"]) if row["lead_time_days"] is not None else None,
            }
        except Exception:
            return None

    def search_live_product(self, keyword: str) -> list[dict[str, Any]]:
        """Lookup operational products in public.products by SKU or name."""
        try:
            with self.engine.connect() as conn:
                rows = conn.execute(
                    text(
                        """
                        SELECT p.sku, p.name, p.status,
                               COALESCE(ib.quantity_on_hand, 0) AS quantity_on_hand,
                               ip.minimum_quantity, ip.maximum_quantity, ip.safety_stock, ip.lead_time_days
                        FROM public.products p
                        LEFT JOIN public.inventory_balances ib ON ib.product_id = p.id
                        LEFT JOIN public.inventory_policies ip ON ip.product_id = p.id
                        WHERE LOWER(p.sku) LIKE LOWER(:kw) OR LOWER(p.name) LIKE LOWER(:kw)
                        ORDER BY p.sku ASC
                        LIMIT 5
                        """
                    ),
                    {"kw": f"%{keyword}%"},
                ).mappings().all()
            return [dict(r) for r in rows]
        except Exception:
            return []

    def lookup_product_by_code_or_sku(self, code: str) -> dict[str, Any] | None:
        """Resolve a scanned QR/Barcode identifier or SKU to full live warehouse product info + last inbound datetime."""
        clean = str(code or "").strip()
        if not clean:
            return None
        try:
            with self.engine.connect() as conn:
                row = conn.execute(
                    text(
                        """
                        SELECT
                            p.id,
                            p.sku,
                            p.name,
                            COALESCE(c.name, '—') AS category,
                            p.status,
                            COALESCE(ib.quantity_on_hand, 0) AS quantity_on_hand,
                            ip.minimum_quantity,
                            ip.maximum_quantity,
                            ip.safety_stock,
                            ip.lead_time_days,
                            pi.identifier_value AS matched_identifier,
                            pi.identifier_type,
                            (
                                SELECT MAX(t.created_at)
                                FROM public.inventory_transactions t
                                WHERE t.product_id = p.id AND t.quantity_delta > 0
                            ) AS last_inbound_at,
                            (
                                SELECT t2.quantity_delta
                                FROM public.inventory_transactions t2
                                WHERE t2.product_id = p.id AND t2.quantity_delta > 0
                                ORDER BY t2.created_at DESC
                                LIMIT 1
                            ) AS last_inbound_qty
                        FROM public.products p
                        LEFT JOIN public.categories c ON c.id = p.category_id
                        LEFT JOIN public.inventory_balances ib ON ib.product_id = p.id
                        LEFT JOIN public.inventory_policies ip ON ip.product_id = p.id
                        LEFT JOIN public.product_identifiers pi
                            ON pi.product_id = p.id
                           AND pi.is_active = TRUE
                           AND LOWER(pi.identifier_value) = LOWER(:code)
                        WHERE LOWER(p.sku) = LOWER(:code)
                           OR pi.id IS NOT NULL
                        ORDER BY CASE WHEN pi.id IS NOT NULL THEN 0 ELSE 1 END
                        LIMIT 1
                        """
                    ),
                    {"code": clean},
                ).mappings().first()
            if not row:
                return None
            return {
                "sku": str(row["sku"]),
                "name": str(row["name"]),
                "category": str(row["category"]),
                "status": str(row["status"]),
                "quantity_on_hand": int(row["quantity_on_hand"] or 0),
                "minimum_quantity": int(row["minimum_quantity"]) if row["minimum_quantity"] is not None else None,
                "maximum_quantity": int(row["maximum_quantity"]) if row["maximum_quantity"] is not None else None,
                "safety_stock": int(row["safety_stock"]) if row["safety_stock"] is not None else None,
                "lead_time_days": int(row["lead_time_days"]) if row["lead_time_days"] is not None else None,
                "matched_identifier": str(row["matched_identifier"]) if row["matched_identifier"] else None,
                "identifier_type": str(row["identifier_type"]) if row["identifier_type"] else None,
                "last_inbound_at": row["last_inbound_at"].isoformat() if row["last_inbound_at"] else None,
                "last_inbound_qty": int(row["last_inbound_qty"]) if row["last_inbound_qty"] is not None else None,
            }
        except Exception:
            return None

    def list_live_products_with_inbound(self) -> list[dict[str, Any]]:
        """Return all live products with current stock and latest inbound datetime for receipt cross-checking."""
        try:
            with self.engine.connect() as conn:
                rows = conn.execute(
                    text(
                        """
                        WITH latest_in AS (
                            SELECT product_id, MAX(created_at) AS last_inbound_at
                            FROM public.inventory_transactions
                            WHERE quantity_delta > 0
                            GROUP BY product_id
                        )
                        SELECT
                            p.sku,
                            p.name,
                            p.status,
                            COALESCE(ib.quantity_on_hand, 0) AS quantity_on_hand,
                            li.last_inbound_at
                        FROM public.products p
                        LEFT JOIN public.inventory_balances ib ON ib.product_id = p.id
                        LEFT JOIN latest_in li ON li.product_id = p.id
                        ORDER BY p.sku ASC
                        """
                    )
                ).mappings().all()
            return [
                {
                    "sku": str(r["sku"]),
                    "name": str(r["name"]),
                    "status": str(r["status"]),
                    "quantity_on_hand": int(r["quantity_on_hand"] or 0),
                    "last_inbound_at": r["last_inbound_at"].isoformat() if r["last_inbound_at"] else None,
                }
                for r in rows
            ]
        except Exception:
            return []

    def get_product_names_map(self) -> dict[str, str]:
        """Return `{SKU_UPPER: product_name}` map from public.products for enriching chat list items."""
        try:
            with self.engine.connect() as conn:
                rows = conn.execute(text("SELECT sku, name FROM public.products")).all()
            return {str(r[0]).upper(): str(r[1]) for r in rows if r[0]}
        except Exception:
            return {}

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
        """Build operational warehouse status & flexible-horizon AI recommendation report."""
        from app.services.report_service import generate_operational_inventory_report

        return generate_operational_inventory_report(
            engine=self.engine,
            schema=self.schema,
            artifacts_dir=self.artifacts_dir,
            horizon_days=horizon_days,
            warehouse_id=warehouse_id,
            risk_level=risk_level,
            stock_status=stock_status,
            search=search,
            refresh=refresh,
        )
