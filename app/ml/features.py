"""Time-series feature engineering for multi-SKU / multi-warehouse demand forecasting.

All lag and rolling features are strictly computed from past values (shifted by >= 1 day)
to prevent any data leakage during training and to match recursive multi-step forecasting.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

import numpy as np
import pandas as pd

LAG_WINDOWS: tuple[int, ...] = (1, 2, 3, 7, 14, 21, 28)
ROLLING_WINDOWS: tuple[int, ...] = (7, 14, 28)

FEATURE_COLUMNS: tuple[str, ...] = (
    # Categorical / series identifiers (integer-encoded)
    "source_code",
    "warehouse_code",
    "sku_code",
    "category_code",
    "is_promotion",
    # Calendar features
    "day_of_week",
    "day_of_month",
    "month",
    "week_of_year",
    "is_weekend",
    "dow_sin",
    "dow_cos",
    "month_sin",
    "month_cos",
    # Lag features
    "lag_1",
    "lag_2",
    "lag_3",
    "lag_7",
    "lag_14",
    "lag_21",
    "lag_28",
    # Rolling statistics (strictly past values via shift(1))
    "rolling_mean_7",
    "rolling_std_7",
    "rolling_max_7",
    "rolling_mean_14",
    "rolling_std_14",
    "rolling_mean_28",
    "rolling_std_28",
    "trend_7_28",
)


@dataclass
class FeatureEncoder:
    """Deterministic integer encoder for categorical series identifiers with unseen-value fallback (-1)."""

    source_map: dict[str, int] = field(default_factory=dict)
    warehouse_map: dict[str, int] = field(default_factory=dict)
    sku_map: dict[str, int] = field(default_factory=dict)
    category_map: dict[str, int] = field(default_factory=dict)

    @classmethod
    def fit(cls, df: pd.DataFrame) -> "FeatureEncoder":
        def _make_map(series: pd.Series) -> dict[str, int]:
            vals = sorted(str(v) for v in series.dropna().unique())
            return {v: idx for idx, v in enumerate(vals)}

        return cls(
            source_map=_make_map(df["source_dataset"]),
            warehouse_map=_make_map(df["warehouse_id"]),
            sku_map=_make_map(df["sku_id"]),
            category_map=_make_map(df["category"]) if "category" in df.columns else {},
        )

    def encode_meta(
        self,
        source_dataset: str,
        warehouse_id: str,
        sku_id: str,
        category: str | None = None,
    ) -> dict[str, int]:
        return {
            "source_code": self.source_map.get(str(source_dataset), -1),
            "warehouse_code": self.warehouse_map.get(str(warehouse_id), -1),
            "sku_code": self.sku_map.get(str(sku_id), -1),
            "category_code": self.category_map.get(str(category), -1) if category is not None else -1,
        }


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add calendar and cyclical time features from df['date']."""
    dt = pd.to_datetime(df["date"])
    dow = dt.dt.dayofweek.astype(int)
    dom = dt.dt.day.astype(int)
    month = dt.dt.month.astype(int)
    woy = dt.dt.isocalendar().week.astype(int)

    df["day_of_week"] = dow
    df["day_of_month"] = dom
    df["month"] = month
    df["week_of_year"] = woy
    df["is_weekend"] = (dow >= 5).astype(int)
    df["dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0)
    df["dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0)
    df["month_sin"] = np.sin(2.0 * np.pi * month / 12.0)
    df["month_cos"] = np.cos(2.0 * np.pi * month / 12.0)
    return df


def build_feature_table(
    df: pd.DataFrame,
    encoder: FeatureEncoder | None = None,
    drop_na_lags: bool = True,
) -> tuple[pd.DataFrame, FeatureEncoder]:
    """Build full leak-free time-series feature table from normalized daily demand data."""
    if df.empty:
        raise ValueError("Input demand DataFrame is empty.")

    work = df.copy()
    work["date"] = pd.to_datetime(work["date"])
    work["outbound_qty"] = pd.to_numeric(work["outbound_qty"], errors="coerce").fillna(0.0).clip(lower=0.0)
    if "category" not in work.columns:
        work["category"] = None
    if "is_promotion" not in work.columns:
        work["is_promotion"] = False
    work["is_promotion"] = work["is_promotion"].astype(bool).astype(int)

    work = work.sort_values(["source_dataset", "warehouse_id", "sku_id", "date"]).reset_index(drop=True)

    enc = encoder or FeatureEncoder.fit(work)
    work["source_code"] = work["source_dataset"].astype(str).map(enc.source_map).fillna(-1).astype(int)
    work["warehouse_code"] = work["warehouse_id"].astype(str).map(enc.warehouse_map).fillna(-1).astype(int)
    work["sku_code"] = work["sku_id"].astype(str).map(enc.sku_map).fillna(-1).astype(int)
    work["category_code"] = (
        work["category"].where(work["category"].notna(), "__NONE__").astype(str).map(enc.category_map).fillna(-1).astype(int)
    )

    work = add_calendar_features(work)

    group_keys = ["source_dataset", "warehouse_id", "sku_id"]
    grouped = work.groupby(group_keys, sort=False)["outbound_qty"]

    for lag in LAG_WINDOWS:
        work[f"lag_{lag}"] = grouped.shift(lag)

    # Shift by 1 before rolling to ensure zero target leakage
    shifted = grouped.shift(1)
    shifted_group = shifted.groupby([work["source_dataset"], work["warehouse_id"], work["sku_id"]], sort=False)

    work["rolling_mean_7"] = shifted_group.transform(lambda s: s.rolling(7, min_periods=1).mean())
    work["rolling_std_7"] = shifted_group.transform(lambda s: s.rolling(7, min_periods=2).std()).fillna(0.0)
    work["rolling_max_7"] = shifted_group.transform(lambda s: s.rolling(7, min_periods=1).max())

    work["rolling_mean_14"] = shifted_group.transform(lambda s: s.rolling(14, min_periods=1).mean())
    work["rolling_std_14"] = shifted_group.transform(lambda s: s.rolling(14, min_periods=2).std()).fillna(0.0)

    work["rolling_mean_28"] = shifted_group.transform(lambda s: s.rolling(28, min_periods=1).mean())
    work["rolling_std_28"] = shifted_group.transform(lambda s: s.rolling(28, min_periods=2).std()).fillna(0.0)

    work["trend_7_28"] = work["rolling_mean_7"] / (work["rolling_mean_28"] + 1e-3)

    if drop_na_lags:
        work = work.dropna(subset=[f"lag_{max(LAG_WINDOWS)}"]).reset_index(drop=True)
    else:
        for col in FEATURE_COLUMNS:
            work[col] = work[col].fillna(0.0)

    return work, enc


def build_next_step_feature_vector(
    history_outbound: list[float],
    target_date: date,
    meta_codes: dict[str, int],
    is_promotion: bool = False,
) -> np.ndarray:
    """Build a single-row feature vector matching FEATURE_COLUMNS for recursive multi-step forecasting."""
    n = len(history_outbound)
    if n == 0:
        hist = [0.0]
        n = 1
    else:
        hist = history_outbound

    def _lag(k: int) -> float:
        return float(hist[-k]) if n >= k else float(hist[0])

    w7 = np.asarray(hist[-7:], dtype=float)
    w14 = np.asarray(hist[-14:], dtype=float)
    w28 = np.asarray(hist[-28:], dtype=float)

    rm7 = float(np.mean(w7))
    rs7 = float(np.std(w7, ddof=1)) if len(w7) > 1 else 0.0
    rmax7 = float(np.max(w7))
    rm14 = float(np.mean(w14))
    rs14 = float(np.std(w14, ddof=1)) if len(w14) > 1 else 0.0
    rm28 = float(np.mean(w28))
    rs28 = float(np.std(w28, ddof=1)) if len(w28) > 1 else 0.0
    trend = rm7 / (rm28 + 1e-3)

    dow = target_date.weekday()
    dom = target_date.day
    month = target_date.month
    woy = int(target_date.isocalendar().week)
    is_weekend = 1 if dow >= 5 else 0

    values = [
        meta_codes.get("source_code", -1),
        meta_codes.get("warehouse_code", -1),
        meta_codes.get("sku_code", -1),
        meta_codes.get("category_code", -1),
        1 if is_promotion else 0,
        dow,
        dom,
        month,
        woy,
        is_weekend,
        float(np.sin(2.0 * np.pi * dow / 7.0)),
        float(np.cos(2.0 * np.pi * dow / 7.0)),
        float(np.sin(2.0 * np.pi * month / 12.0)),
        float(np.cos(2.0 * np.pi * month / 12.0)),
        _lag(1),
        _lag(2),
        _lag(3),
        _lag(7),
        _lag(14),
        _lag(21),
        _lag(28),
        rm7,
        rs7,
        rmax7,
        rm14,
        rs14,
        rm28,
        rs28,
        trend,
    ]
    return np.asarray(values, dtype=float).reshape(1, -1)
