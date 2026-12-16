"""Memory-safe ETL extractors & normalizers for the 3 raw WMS/retail datasets."""

from __future__ import annotations

import os
from datetime import date, timedelta
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from sqlalchemy import text
from sqlalchemy.engine import Engine

from app.etl.schema import validate_normalized_dataframe


def resolve_raw_csv(raw_dir: Path, filename: str) -> Path:
    """Resolve CSV path supporting both flat files and nested folder extractions (e.g. train.csv/train.csv)."""
    direct = raw_dir / filename
    if direct.is_file():
        return direct
    if direct.is_dir():
        nested = direct / filename
        if nested.is_file():
            return nested
        csvs = list(direct.glob("*.csv"))
        if csvs:
            return csvs[0]
    raise FileNotFoundError(f"Could not locate raw CSV '{filename}' under {raw_dir}")


def simulate_inventory_flow(
    outbound: np.ndarray,
    returns: np.ndarray | None = None,
    review_days: int = 7,
    target_days: int = 14,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministically reconstruct physically consistent inbound_qty and closing_stock for sales-only datasets.

    Guarantees:
      - inbound_qty[t] >= 0
      - closing_stock[t] >= 0
      - closing_stock[t] = closing_stock[t-1] + inbound_qty[t] - outbound[t]
    """
    n = len(outbound)
    if n == 0:
        return np.array([], dtype=float), np.array([], dtype=float)

    outbound_clean = np.maximum(np.asarray(outbound, dtype=float), 0.0)
    returns_clean = (
        np.maximum(np.asarray(returns, dtype=float), 0.0)
        if returns is not None
        else np.zeros(n, dtype=float)
    )

    avg_daily = float(max(np.mean(outbound_clean), 1.0))
    reorder_point = max(float(review_days) * avg_daily, float(np.percentile(outbound_clean, 75)) * 2.0)
    target_stock = max(float(target_days) * avg_daily, reorder_point * 2.0)

    stock = round(target_stock)
    inbound_arr = np.zeros(n, dtype=float)
    closing_arr = np.zeros(n, dtype=float)

    for i in range(n):
        demand = outbound_clean[i]
        ret = returns_clean[i]
        available_before_order = stock + ret

        order_qty = 0.0
        if available_before_order < demand:
            # Emergency + replenishment order so closing stock never drops below zero
            order_qty = round((target_stock + demand) - available_before_order)
        elif available_before_order - demand <= reorder_point:
            order_qty = round(target_stock - (available_before_order - demand))

        inbound_total = max(ret + max(order_qty, 0.0), 0.0)
        stock = max(stock + inbound_total - demand, 0.0)
        inbound_arr[i] = inbound_total
        closing_arr[i] = stock

    return inbound_arr, closing_arr


def extract_demand_forecasting(raw_dir: Path) -> tuple[pd.DataFrame, dict]:
    """Extract and normalize archive 1: demand_forecasting.csv."""
    csv_path = resolve_raw_csv(raw_dir, "demand_forecasting.csv")
    raw_df = pd.read_csv(csv_path)
    raw_rows = len(raw_df)

    normalized = pd.DataFrame(
        {
            "date": raw_df["Date"],
            "sku_id": raw_df["Product ID"],
            "warehouse_id": raw_df["Store ID"],
            "inbound_qty": raw_df["Units Ordered"],
            "outbound_qty": raw_df["Units Sold"],
            "closing_stock": raw_df["Inventory Level"],
            "source_dataset": "demand_forecasting",
            "category": raw_df.get("Category"),
            "unit_price": raw_df.get("Price"),
            "is_promotion": pd.to_numeric(raw_df.get("Promotion", 0), errors="coerce").fillna(0) > 0,
            "is_stock_simulated": False,
        }
    )

    clean = validate_normalized_dataframe(normalized)
    stats = {
        "source": "demand_forecasting",
        "file": str(csv_path),
        "raw_rows": raw_rows,
        "clean_rows": len(clean),
        "dropped_rows": max(raw_rows - len(clean), 0),
        "unique_skus": int(clean["sku_id"].nunique()),
        "unique_warehouses": int(clean["warehouse_id"].nunique()),
        "date_min": str(clean["date"].min()) if len(clean) else None,
        "date_max": str(clean["date"].max()) if len(clean) else None,
    }
    return clean, stats


def extract_m5(
    raw_dir: Path,
    max_series: int = 100,
    window_days: int = 365,
) -> tuple[pd.DataFrame, dict]:
    """Extract and normalize M5 forecasting accuracy dataset (recent contiguous window, balanced top series)."""
    calendar_path = resolve_raw_csv(raw_dir, "calendar.csv")
    try:
        sales_path = resolve_raw_csv(raw_dir, "sales_train_evaluation.csv")
    except FileNotFoundError:
        sales_path = resolve_raw_csv(raw_dir, "sales_train_validation.csv")

    # Read header only to pick the most recent window_days day columns
    header_cols = pd.read_csv(sales_path, nrows=0).columns.tolist()
    day_cols = [c for c in header_cols if c.startswith("d_")]
    selected_day_cols = day_cols[-window_days:] if len(day_cols) > window_days else day_cols
    meta_cols = ["item_id", "cat_id", "store_id"]
    usecols = meta_cols + selected_day_cols

    sales_df = pd.read_csv(sales_path, usecols=usecols)
    raw_series_count = len(sales_df)

    # Rank series by total sales in the selected window, balanced across stores
    sales_df["_total_sales"] = sales_df[selected_day_cols].clip(lower=0).sum(axis=1)
    sales_df = sales_df[sales_df["_total_sales"] > 0].copy()

    n_stores = max(int(sales_df["store_id"].nunique()), 1)
    per_store = max(1, max_series // n_stores)
    selected = (
        sales_df.sort_values(["store_id", "_total_sales"], ascending=[True, False])
        .groupby("store_id", group_keys=False)
        .head(per_store)
    )
    if len(selected) < max_series:
        remaining = sales_df.drop(index=selected.index).nlargest(
            max_series - len(selected), "_total_sales"
        )
        selected = pd.concat([selected, remaining], ignore_index=True)
    else:
        selected = selected.head(max_series).reset_index(drop=True)

    selected = selected.drop(columns=["_total_sales"])

    # Melt to long daily format
    melted = selected.melt(
        id_vars=meta_cols,
        value_vars=selected_day_cols,
        var_name="d",
        value_name="outbound_qty",
    )

    calendar_df = pd.read_csv(calendar_path, usecols=["d", "date", "event_name_1"])
    calendar_df["is_promotion"] = calendar_df["event_name_1"].notna()
    merged = melted.merge(calendar_df[["d", "date", "is_promotion"]], on="d", how="left")
    merged = merged.sort_values(["store_id", "item_id", "date"]).reset_index(drop=True)

    # Deterministic inventory flow reconstruction per (store_id, item_id)
    inbound_col = np.zeros(len(merged), dtype=float)
    closing_col = np.zeros(len(merged), dtype=float)
    for _, idx in merged.groupby(["store_id", "item_id"], sort=False).groups.items():
        pos = np.asarray(idx)
        inb, cls = simulate_inventory_flow(merged.loc[pos, "outbound_qty"].to_numpy())
        inbound_col[pos] = inb
        closing_col[pos] = cls

    normalized = pd.DataFrame(
        {
            "date": merged["date"],
            "sku_id": merged["item_id"],
            "warehouse_id": merged["store_id"],
            "inbound_qty": inbound_col,
            "outbound_qty": merged["outbound_qty"],
            "closing_stock": closing_col,
            "source_dataset": "m5",
            "category": merged["cat_id"],
            "unit_price": None,
            "is_promotion": merged["is_promotion"].fillna(False),
            "is_stock_simulated": True,
        }
    )

    raw_rows = len(normalized)
    clean = validate_normalized_dataframe(normalized)
    stats = {
        "source": "m5",
        "file": str(sales_path),
        "raw_total_series": raw_series_count,
        "selected_series": int(len(selected)),
        "window_days": len(selected_day_cols),
        "raw_rows": raw_rows,
        "clean_rows": len(clean),
        "dropped_rows": max(raw_rows - len(clean), 0),
        "unique_skus": int(clean["sku_id"].nunique()),
        "unique_warehouses": int(clean["warehouse_id"].nunique()),
        "date_min": str(clean["date"].min()) if len(clean) else None,
        "date_max": str(clean["date"].max()) if len(clean) else None,
    }
    return clean, stats


def _find_date_byte_offset(csv_path: Path, target_date_str: str) -> int:
    """Binary search sorted Favorita train.csv by byte offset to jump directly to target_date_str."""
    file_size = os.path.getsize(csv_path)
    if file_size < 5 * 1024 * 1024:
        return 0

    with open(csv_path, "rb") as f:
        header = f.readline()
        header_end = f.tell()
        low = header_end
        high = file_size

        while low < high:
            mid = (low + high) // 2
            f.seek(mid)
            f.readline()  # align to next full line
            line_start = f.tell()
            line = f.readline()
            if not line:
                high = mid
                continue
            parts = line.decode("utf-8", errors="ignore").split(",", 2)
            if len(parts) < 2:
                low = line_start + len(line)
                continue
            row_date = parts[1].strip()
            if row_date < target_date_str:
                low = line_start + len(line)
            else:
                high = mid

        # Rewind slightly (64 KB) to guarantee we never miss the first row of target_date_str
        rewind_pos = max(header_end, low - 65536)
        f.seek(rewind_pos)
        if rewind_pos > header_end:
            f.readline()
        return f.tell()


def _detect_favorita_end_date(csv_path: Path) -> date:
    """Read the tail of sorted Favorita train.csv to find the last date."""
    file_size = os.path.getsize(csv_path)
    with open(csv_path, "rb") as f:
        f.seek(max(0, file_size - 4096))
        tail_lines = f.read().decode("utf-8", errors="ignore").strip().splitlines()
    for line in reversed(tail_lines):
        parts = line.split(",")
        if len(parts) >= 2:
            parsed = pd.to_datetime(parts[1].strip(), errors="coerce")
            if pd.notna(parsed):
                return parsed.date()
    raise ValueError(f"Could not detect end date in {csv_path}")


def extract_favorita(
    raw_dir: Path,
    max_series: int = 100,
    window_days: int = 365,
    target_stores: Iterable[int] = (1, 3, 25, 44, 47),
    chunksize: int = 500_000,
) -> tuple[pd.DataFrame, dict]:
    """Stream-extract and normalize Favorita Grocery Sales (5GB-safe via byte-offset seek + chunked filter)."""
    train_path = resolve_raw_csv(raw_dir, "train.csv")
    items_path = resolve_raw_csv(raw_dir, "items.csv")

    items_df = pd.read_csv(items_path, usecols=["item_nbr", "family"])
    item_family_map = dict(zip(items_df["item_nbr"], items_df["family"]))

    end_date = _detect_favorita_end_date(train_path)
    start_date = end_date - timedelta(days=window_days - 1)
    start_date_str = start_date.isoformat()
    store_set = set(int(s) for s in target_stores)

    offset = _find_date_byte_offset(train_path, start_date_str)
    filtered_chunks: list[pd.DataFrame] = []
    scanned_rows = 0

    col_names = ["id", "date", "store_nbr", "item_nbr", "unit_sales", "onpromotion"]
    with open(train_path, "r", encoding="utf-8", errors="ignore") as f:
        if offset == 0:
            reader = pd.read_csv(
                f,
                usecols=["date", "store_nbr", "item_nbr", "unit_sales", "onpromotion"],
                dtype={"date": "string", "store_nbr": "int32", "item_nbr": "int32", "unit_sales": "float64", "onpromotion": "object"},
                chunksize=chunksize,
            )
        else:
            f.seek(offset)
            reader = pd.read_csv(
                f,
                names=col_names,
                header=None,
                usecols=["date", "store_nbr", "item_nbr", "unit_sales", "onpromotion"],
                dtype={"date": "string", "store_nbr": "int32", "item_nbr": "int32", "unit_sales": "float64", "onpromotion": "object"},
                chunksize=chunksize,
            )

        for chunk in reader:
            scanned_rows += len(chunk)
            mask = (chunk["date"] >= start_date_str) & (chunk["store_nbr"].isin(store_set))
            sub = chunk.loc[mask]
            if not sub.empty:
                filtered_chunks.append(sub)

    if not filtered_chunks:
        empty = validate_normalized_dataframe(
            pd.DataFrame(
                columns=[
                    "date",
                    "sku_id",
                    "warehouse_id",
                    "inbound_qty",
                    "outbound_qty",
                    "closing_stock",
                    "source_dataset",
                ]
            )
        )
        return empty, {"source": "favorita", "file": str(train_path), "raw_rows": 0, "clean_rows": 0}

    df = pd.concat(filtered_chunks, ignore_index=True)
    df["unit_sales"] = pd.to_numeric(df["unit_sales"], errors="coerce").fillna(0.0)
    df["outbound_qty"] = df["unit_sales"].clip(lower=0.0)
    df["return_qty"] = (-df["unit_sales"]).clip(lower=0.0)
    df["is_promotion"] = df["onpromotion"].astype("string").str.lower().isin({"true", "1", "1.0"})

    # Rank top (store_nbr, item_nbr) series balanced across target stores
    series_stats = (
        df.groupby(["store_nbr", "item_nbr"], as_index=False)
        .agg(active_days=("date", "nunique"), total_sales=("outbound_qty", "sum"))
    )
    n_stores = max(int(series_stats["store_nbr"].nunique()), 1)
    per_store = max(1, max_series // n_stores)
    top_series = (
        series_stats.sort_values(["store_nbr", "active_days", "total_sales"], ascending=[True, False, False])
        .groupby("store_nbr", group_keys=False)
        .head(per_store)
    )
    if len(top_series) < max_series:
        remaining = series_stats.drop(index=top_series.index).nlargest(
            max_series - len(top_series), ["active_days", "total_sales"]
        )
        top_series = pd.concat([top_series, remaining], ignore_index=True)
    else:
        top_series = top_series.head(max_series).reset_index(drop=True)

    df = df.merge(top_series[["store_nbr", "item_nbr"]], on=["store_nbr", "item_nbr"], how="inner")
    df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.date
    df = df.dropna(subset=["date"])

    # Aggregate in case any duplicate rows exist per (store, item, date)
    daily = (
        df.groupby(["store_nbr", "item_nbr", "date"], as_index=False)
        .agg(
            outbound_qty=("outbound_qty", "sum"),
            return_qty=("return_qty", "sum"),
            is_promotion=("is_promotion", "max"),
        )
    )

    # Reindex to contiguous daily calendar per series (Favorita omits zero-sale days!)
    actual_min = max(start_date, daily["date"].min())
    actual_max = min(end_date, daily["date"].max())
    full_dates = pd.date_range(actual_min, actual_max, freq="D").date

    series_frames: list[pd.DataFrame] = []
    for (store_nbr, item_nbr), grp in daily.groupby(["store_nbr", "item_nbr"], sort=True):
        reindexed = (
            grp.set_index("date")
            .reindex(full_dates)
            .reset_index()
            .rename(columns={"index": "date"})
        )
        reindexed["outbound_qty"] = reindexed["outbound_qty"].fillna(0.0)
        reindexed["return_qty"] = reindexed["return_qty"].fillna(0.0)
        reindexed["is_promotion"] = (
            reindexed["is_promotion"].astype("boolean").fillna(False).astype(bool)
        )

        inbound_arr, closing_arr = simulate_inventory_flow(
            reindexed["outbound_qty"].to_numpy(),
            returns=reindexed["return_qty"].to_numpy(),
        )
        series_frames.append(
            pd.DataFrame(
                {
                    "date": reindexed["date"],
                    "sku_id": f"FAV_{int(item_nbr)}",
                    "warehouse_id": f"FAV_STORE_{int(store_nbr)}",
                    "inbound_qty": inbound_arr,
                    "outbound_qty": reindexed["outbound_qty"],
                    "closing_stock": closing_arr,
                    "source_dataset": "favorita",
                    "category": item_family_map.get(int(item_nbr)),
                    "unit_price": None,
                    "is_promotion": reindexed["is_promotion"],
                    "is_stock_simulated": True,
                }
            )
        )

    normalized = pd.concat(series_frames, ignore_index=True)
    raw_rows = len(normalized)
    clean = validate_normalized_dataframe(normalized)
    stats = {
        "source": "favorita",
        "file": str(train_path),
        "scanned_tail_rows": scanned_rows,
        "selected_series": int(len(top_series)),
        "window_days": len(full_dates),
        "raw_rows": raw_rows,
        "clean_rows": len(clean),
        "dropped_rows": max(raw_rows - len(clean), 0),
        "unique_skus": int(clean["sku_id"].nunique()),
        "unique_warehouses": int(clean["warehouse_id"].nunique()),
        "date_min": str(clean["date"].min()) if len(clean) else None,
        "date_max": str(clean["date"].max()) if len(clean) else None,
    }
    return clean, stats


def reconstruct_closing_stock_backwards(
    inbound: np.ndarray,
    outbound: np.ndarray,
    final_stock: float,
) -> np.ndarray:
    """Reconstruct exact historical daily closing_stock backwards from real current quantity_on_hand."""
    n = len(outbound)
    if n == 0:
        return np.array([], dtype=float)
    closing = np.zeros(n, dtype=float)
    stock = max(float(final_stock), 0.0)
    closing[-1] = stock
    for i in range(n - 1, 0, -1):
        # closing[i] = closing[i-1] + inbound[i] - outbound[i]
        prev_stock = stock - float(inbound[i]) + float(outbound[i])
        stock = max(prev_stock, 0.0)
        closing[i - 1] = stock
    return closing


def extract_wms_live(
    engine: Engine,
    window_days: int = 365,
    warehouse_id: str = "MAIN_WMS",
) -> tuple[pd.DataFrame, dict]:
    """Read-only extraction of all live operational SKUs from public.products + inventory_transactions."""
    with engine.connect() as conn:
        products_df = pd.read_sql(
            text(
                """
                SELECT p.id AS product_id, p.sku, p.name, p.status,
                       c.name AS category,
                       COALESCE(ib.quantity_on_hand, 0) AS quantity_on_hand
                FROM public.products p
                LEFT JOIN public.categories c ON c.id = p.category_id
                LEFT JOIN public.inventory_balances ib ON ib.product_id = p.id
                ORDER BY p.sku
                """
            ),
            conn,
        )
        max_tx_date = conn.execute(
            text("SELECT MAX(created_at)::date FROM public.inventory_transactions")
        ).scalar()

        if products_df.empty or max_tx_date is None:
            empty = validate_normalized_dataframe(
                pd.DataFrame(
                    columns=[
                        "date",
                        "sku_id",
                        "warehouse_id",
                        "inbound_qty",
                        "outbound_qty",
                        "closing_stock",
                        "source_dataset",
                    ]
                )
            )
            return empty, {"source": "wms_live", "raw_rows": 0, "clean_rows": 0}

        end_date: date = max_tx_date
        start_date: date = end_date - timedelta(days=window_days - 1)

        daily_tx_df = pd.read_sql(
            text(
                """
                SELECT
                    product_id,
                    created_at::date AS tx_date,
                    SUM(CASE WHEN quantity_delta > 0 THEN quantity_delta ELSE 0 END) AS inbound_qty,
                    SUM(CASE WHEN quantity_delta < 0 THEN ABS(quantity_delta) ELSE 0 END) AS outbound_qty
                FROM public.inventory_transactions
                WHERE created_at::date >= :start_date
                  AND created_at::date <= :end_date
                GROUP BY product_id, created_at::date
                """
            ),
            conn,
            params={"start_date": start_date, "end_date": end_date},
        )

    full_dates = pd.date_range(start_date, end_date, freq="D").date
    tx_by_pid = {
        pid: grp.set_index("tx_date")
        for pid, grp in daily_tx_df.groupby("product_id", sort=False)
    }

    frames: list[pd.DataFrame] = []
    for row in products_df.itertuples(index=False):
        pid = row.product_id
        sku = str(row.sku).strip()
        if not sku:
            continue
        grp = tx_by_pid.get(pid)
        if grp is not None:
            reindexed = grp.reindex(full_dates)
            inb = pd.to_numeric(reindexed["inbound_qty"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
            out = pd.to_numeric(reindexed["outbound_qty"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        else:
            inb = np.zeros(len(full_dates), dtype=float)
            out = np.zeros(len(full_dates), dtype=float)

        closing = reconstruct_closing_stock_backwards(inb, out, float(row.quantity_on_hand))
        frames.append(
            pd.DataFrame(
                {
                    "date": full_dates,
                    "sku_id": sku,
                    "warehouse_id": warehouse_id,
                    "inbound_qty": inb,
                    "outbound_qty": out,
                    "closing_stock": closing,
                    "source_dataset": "wms_live",
                    "category": row.category,
                    "unit_price": None,
                    "is_promotion": False,
                    "is_stock_simulated": False,
                }
            )
        )

    normalized = pd.concat(frames, ignore_index=True)
    raw_rows = len(normalized)
    clean = validate_normalized_dataframe(normalized)
    stats = {
        "source": "wms_live",
        "file": "public.products + public.inventory_transactions",
        "total_live_products": int(len(products_df)),
        "window_days": len(full_dates),
        "raw_rows": raw_rows,
        "clean_rows": len(clean),
        "dropped_rows": max(raw_rows - len(clean), 0),
        "unique_skus": int(clean["sku_id"].nunique()),
        "unique_warehouses": int(clean["warehouse_id"].nunique()),
        "date_min": str(clean["date"].min()) if len(clean) else None,
        "date_max": str(clean["date"].max()) if len(clean) else None,
    }
    return clean, stats
