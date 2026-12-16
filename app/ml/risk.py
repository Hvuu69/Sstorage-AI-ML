"""Inventory risk evaluation: days of supply, safety stock, reorder point, stockout/overstock alerts."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class InventoryRiskAssessment:
    sku_id: str
    warehouse_id: str
    source_dataset: str
    horizon_days: int
    current_stock: float
    avg_daily_forecast: float
    total_forecast_demand: float
    demand_std: float
    lead_time_days: int
    safety_stock: float
    reorder_point: float
    days_of_supply: float | None
    risk_level: str  # CRITICAL_STOCKOUT | UNDERSTOCK | HEALTHY | OVERSTOCK
    recommended_order_qty: float
    message: str

    def to_dict(self) -> dict:
        return asdict(self)


def assess_inventory_risk(
    *,
    sku_id: str,
    warehouse_id: str,
    source_dataset: str,
    current_stock: float,
    forecast_daily_values: Sequence[float],
    historical_demand_std: float | None = None,
    lead_time_days: int = 7,
    service_level_z: float = 1.65,
    overstock_dos_threshold: float = 60.0,
    policy_max_stock: float | None = None,
    policy_min_stock: float | None = None,
    policy_safety_stock: float | None = None,
) -> InventoryRiskAssessment:
    """Compute stockout/understock/overstock risk and suggested replenishment quantity."""
    horizon_days = len(forecast_daily_values)
    if horizon_days < 1:
        raise ValueError("forecast_daily_values must contain at least 1 day.")
    if lead_time_days < 0:
        raise ValueError("lead_time_days must be non-negative.")

    stock = max(float(current_stock), 0.0)
    preds = np.maximum(np.asarray(forecast_daily_values, dtype=float), 0.0)
    total_demand = float(np.sum(preds))
    avg_daily = float(total_demand / horizon_days)

    if historical_demand_std is not None and not np.isnan(historical_demand_std):
        demand_std = max(float(historical_demand_std), 0.0)
    else:
        demand_std = float(np.std(preds, ddof=1)) if len(preds) > 1 else avg_daily * 0.25

    computed_safety = float(service_level_z * demand_std * math.sqrt(max(lead_time_days, 1)))
    safety_stock = (
        max(float(policy_safety_stock), computed_safety)
        if policy_safety_stock is not None
        else computed_safety
    )
    reorder_point = avg_daily * lead_time_days + safety_stock
    if policy_min_stock is not None:
        reorder_point = max(reorder_point, float(policy_min_stock))

    days_of_supply: float | None = None
    if avg_daily > 1e-6:
        days_of_supply = round(stock / avg_daily, 2)

    target_cover_stock = total_demand + safety_stock

    # Classify risk level
    if stock <= 0.0 and avg_daily > 1e-6:
        risk_level = "CRITICAL_STOCKOUT"
    elif days_of_supply is not None and days_of_supply <= max(lead_time_days, 1):
        risk_level = "CRITICAL_STOCKOUT"
    elif stock < reorder_point or stock < target_cover_stock:
        risk_level = "UNDERSTOCK"
    elif (policy_max_stock is not None and stock > policy_max_stock) or (
        days_of_supply is not None and days_of_supply > overstock_dos_threshold
    ) or (avg_daily <= 1e-6 and stock > 0.0):
        risk_level = "OVERSTOCK"
    else:
        risk_level = "HEALTHY"

    if risk_level in ("CRITICAL_STOCKOUT", "UNDERSTOCK"):
        needed = max(target_cover_stock - stock, reorder_point - stock, 0.0)
        recommended_order_qty = float(math.ceil(needed))
    else:
        recommended_order_qty = 0.0

    # Clear Vietnamese operational message
    if risk_level == "CRITICAL_STOCKOUT":
        dos_str = f"{days_of_supply:.1f} ngày" if days_of_supply is not None else "0 ngày"
        message = (
            f"Nguy cơ cạn hàng nghiêm trọng cho {sku_id} ({warehouse_id}): "
            f"tồn hiện tại {stock:.0f}, dự kiến chỉ đủ {dos_str} "
            f"(<= lead time {lead_time_days} ngày). "
            f"Đề xuất nhập khẩn cấp {recommended_order_qty:.0f} đơn vị cho kỳ {horizon_days} ngày."
        )
    elif risk_level == "UNDERSTOCK":
        dos_str = f"{days_of_supply:.1f} ngày" if days_of_supply is not None else "N/A"
        message = (
            f"Cảnh báo thiếu hàng cho {sku_id} ({warehouse_id}): "
            f"tồn hiện tại {stock:.0f} thấp hơn mục tiêu {target_cover_stock:.0f} "
            f"(dự kiến đủ {dos_str}, nhu cầu {horizon_days} ngày tới ~{total_demand:.0f}). "
            f"Gợi ý nhập bổ sung {recommended_order_qty:.0f} đơn vị."
        )
    elif risk_level == "OVERSTOCK":
        dos_str = f"{days_of_supply:.1f} ngày" if days_of_supply is not None else "rất cao (nhu cầu ~0)"
        message = (
            f"Cảnh báo tồn đọng dư thừa cho {sku_id} ({warehouse_id}): "
            f"tồn hiện tại {stock:.0f} (số ngày tồn dự kiến: {dos_str}, "
            f"nhu cầu {horizon_days} ngày tới chỉ ~{total_demand:.0f}). "
            f"Khuyến nghị tạm dừng nhập và xem xét xả/luân chuyển tồn."
        )
    else:
        dos_str = f"{days_of_supply:.1f} ngày" if days_of_supply is not None else "ổn định"
        message = (
            f"Tồn kho ổn định cho {sku_id} ({warehouse_id}): "
            f"tồn hiện tại {stock:.0f}, dự kiến đủ {dos_str} "
            f"(nhu cầu {horizon_days} ngày tới ~{total_demand:.0f}, tồn an toàn {safety_stock:.0f})."
        )

    return InventoryRiskAssessment(
        sku_id=sku_id,
        warehouse_id=warehouse_id,
        source_dataset=source_dataset,
        horizon_days=horizon_days,
        current_stock=round(stock, 2),
        avg_daily_forecast=round(avg_daily, 2),
        total_forecast_demand=round(total_demand, 2),
        demand_std=round(demand_std, 2),
        lead_time_days=int(lead_time_days),
        safety_stock=round(safety_stock, 2),
        reorder_point=round(reorder_point, 2),
        days_of_supply=days_of_supply,
        risk_level=risk_level,
        recommended_order_qty=recommended_order_qty,
        message=message,
    )
