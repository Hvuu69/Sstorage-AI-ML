"""Unit tests for Phase 2 ETL normalization, data integrity, and 3-source extractors."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.config import Settings
from app.etl.extractors import (
    extract_demand_forecasting,
    extract_favorita,
    extract_m5,
    reconstruct_closing_stock_backwards,
    resolve_raw_csv,
    simulate_inventory_flow,
)
from app.etl.pipeline import run_etl_pipeline
from app.etl.schema import REQUIRED_COLUMNS, validate_normalized_dataframe


def test_validate_normalized_dataframe_handles_missing_negatives_and_duplicates() -> None:
    raw = pd.DataFrame(
        [
            {
                "date": "2024-01-01",
                "sku_id": " SKU-1 ",
                "warehouse_id": " WH-1 ",
                "inbound_qty": -5,
                "outbound_qty": 10,
                "closing_stock": None,
                "source_dataset": "demand_forecasting",
                "unit_price": -12.0,
            },
            {
                # Duplicate PK row — quantities should aggregate cleanly
                "date": "2024-01-01",
                "sku_id": "SKU-1",
                "warehouse_id": "WH-1",
                "inbound_qty": 20,
                "outbound_qty": 5,
                "closing_stock": 30,
                "source_dataset": "demand_forecasting",
                "unit_price": 15.5,
            },
            {
                # Invalid date — must be dropped
                "date": "not-a-date",
                "sku_id": "SKU-2",
                "warehouse_id": "WH-1",
                "inbound_qty": 1,
                "outbound_qty": 1,
                "closing_stock": 1,
                "source_dataset": "demand_forecasting",
            },
            {
                # Invalid source — must be dropped
                "date": "2024-01-02",
                "sku_id": "SKU-3",
                "warehouse_id": "WH-1",
                "inbound_qty": 1,
                "outbound_qty": 1,
                "closing_stock": 1,
                "source_dataset": "unknown_source",
            },
        ]
    )

    clean = validate_normalized_dataframe(raw)

    assert len(clean) == 1
    row = clean.iloc[0]
    assert row["date"] == date(2024, 1, 1)
    assert row["sku_id"] == "SKU-1"
    assert row["warehouse_id"] == "WH-1"
    assert row["inbound_qty"] == 20.0
    assert row["outbound_qty"] == 15.0
    assert row["closing_stock"] == 30.0
    assert row["unit_price"] == 15.5
    assert list(REQUIRED_COLUMNS) == list(clean.columns[: len(REQUIRED_COLUMNS)])


def test_simulate_inventory_flow_maintains_conservation_and_non_negativity() -> None:
    outbound = np.array([10.0, 25.0, 0.0, 50.0, 12.0, 8.0, 40.0, 15.0])
    returns = np.array([0.0, 2.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])

    inbound, closing = simulate_inventory_flow(outbound, returns=returns)

    assert len(inbound) == len(outbound)
    assert len(closing) == len(outbound)
    assert (inbound >= 0).all()
    assert (closing >= 0).all()
    # From day 1 onward, conservation law closing[t] = closing[t-1] + inbound[t] - outbound[t]
    for t in range(1, len(outbound)):
        expected = closing[t - 1] + inbound[t] - outbound[t]
        assert np.isclose(closing[t], expected, atol=1e-6)


def test_extract_demand_forecasting_fixture(tmp_path: Path) -> None:
    csv_file = tmp_path / "demand_forecasting.csv"
    pd.DataFrame(
        [
            {
                "Date": "2023-05-01",
                "Store ID": "S001",
                "Product ID": "P0001",
                "Category": "Electronics",
                "Inventory Level": 120,
                "Units Sold": 30,
                "Units Ordered": 50,
                "Price": 49.99,
                "Promotion": 1,
            },
            {
                "Date": "2023-05-02",
                "Store ID": "S001",
                "Product ID": "P0001",
                "Category": "Electronics",
                "Inventory Level": None,
                "Units Sold": -4,
                "Units Ordered": 10,
                "Price": 49.99,
                "Promotion": 0,
            },
        ]
    ).to_csv(csv_file, index=False)

    df, stats = extract_demand_forecasting(tmp_path)

    assert len(df) == 2
    assert stats["clean_rows"] == 2
    assert (df["source_dataset"] == "demand_forecasting").all()
    assert (df["outbound_qty"] >= 0).all()
    assert (df["closing_stock"] >= 0).all()
    assert bool(df.iloc[0]["is_promotion"]) is True
    assert bool(df.iloc[0]["is_stock_simulated"]) is False


def test_extract_m5_fixture(tmp_path: Path) -> None:
    pd.DataFrame(
        [
            {"d": "d_1", "date": "2016-05-20", "event_name_1": None},
            {"d": "d_2", "date": "2016-05-21", "event_name_1": "PromoDay"},
            {"d": "d_3", "date": "2016-05-22", "event_name_1": None},
        ]
    ).to_csv(tmp_path / "calendar.csv", index=False)

    pd.DataFrame(
        [
            {
                "id": "FOODS_1_001_CA_1_evaluation",
                "item_id": "FOODS_1_001",
                "dept_id": "FOODS_1",
                "cat_id": "FOODS",
                "store_id": "CA_1",
                "state_id": "CA",
                "d_1": 5,
                "d_2": 8,
                "d_3": 3,
            },
            {
                "id": "FOODS_1_002_TX_1_evaluation",
                "item_id": "FOODS_1_002",
                "dept_id": "FOODS_1",
                "cat_id": "FOODS",
                "store_id": "TX_1",
                "state_id": "TX",
                "d_1": 0,
                "d_2": 0,
                "d_3": 0,
            },
        ]
    ).to_csv(tmp_path / "sales_train_evaluation.csv", index=False)

    df, stats = extract_m5(tmp_path, max_series=5, window_days=3)

    assert len(df) == 3  # zero-sales series filtered out
    assert stats["selected_series"] == 1
    assert set(df["sku_id"]) == {"FOODS_1_001"}
    assert set(df["warehouse_id"]) == {"CA_1"}
    assert (df["source_dataset"] == "m5").all()
    assert (df["closing_stock"] >= 0).all()
    assert bool(df.loc[df["date"] == date(2016, 5, 21), "is_promotion"].iloc[0]) is True


def test_extract_favorita_nested_folder_fills_missing_dates_and_returns(tmp_path: Path) -> None:
    nested_train_dir = tmp_path / "train.csv"
    nested_train_dir.mkdir()
    pd.DataFrame(
        [
            {"id": 1, "date": "2017-08-13", "store_nbr": 1, "item_nbr": 103665, "unit_sales": 12.0, "onpromotion": True},
            # 2017-08-14 omitted -> must be filled as outbound_qty = 0
            {"id": 2, "date": "2017-08-15", "store_nbr": 1, "item_nbr": 103665, "unit_sales": -2.0, "onpromotion": False},
        ]
    ).to_csv(nested_train_dir / "train.csv", index=False)

    pd.DataFrame(
        [{"item_nbr": 103665, "family": "BREAD/BAKERY", "class": 2712, "perishable": 1}]
    ).to_csv(tmp_path / "items.csv", index=False)

    assert resolve_raw_csv(tmp_path, "train.csv") == nested_train_dir / "train.csv"

    df, stats = extract_favorita(tmp_path, max_series=5, window_days=3, target_stores=(1,))

    assert len(df) == 3  # contiguous 2017-08-13 .. 2017-08-15
    assert stats["selected_series"] == 1
    assert list(df["date"]) == [date(2017, 8, 13), date(2017, 8, 14), date(2017, 8, 15)]
    assert df.iloc[0]["outbound_qty"] == 12.0
    assert df.iloc[1]["outbound_qty"] == 0.0
    assert df.iloc[2]["outbound_qty"] == 0.0  # negative unit_sales clamped to 0 outbound
    assert df.iloc[2]["inbound_qty"] >= 2.0  # return captured as non-negative inbound
    assert df.iloc[0]["category"] == "BREAD/BAKERY"
    assert df.iloc[0]["sku_id"] == "FAV_103665"
    assert df.iloc[0]["warehouse_id"] == "FAV_STORE_1"


def test_run_etl_pipeline_dry_run_all_sources(tmp_path: Path) -> None:
    # Build minimal fixtures for all 3 datasets
    pd.DataFrame(
        [
            {
                "Date": "2024-01-01",
                "Store ID": "S001",
                "Product ID": "P0001",
                "Category": "Toys",
                "Inventory Level": 50,
                "Units Sold": 10,
                "Units Ordered": 15,
                "Price": 20.0,
                "Promotion": 0,
            }
        ]
    ).to_csv(tmp_path / "demand_forecasting.csv", index=False)

    pd.DataFrame([{"d": "d_1", "date": "2016-05-22", "event_name_1": None}]).to_csv(
        tmp_path / "calendar.csv", index=False
    )
    pd.DataFrame(
        [
            {
                "id": "H_1",
                "item_id": "HOBBIES_1_001",
                "dept_id": "HOBBIES_1",
                "cat_id": "HOBBIES",
                "store_id": "CA_1",
                "state_id": "CA",
                "d_1": 4,
            }
        ]
    ).to_csv(tmp_path / "sales_train_evaluation.csv", index=False)

    pd.DataFrame(
        [{"id": 1, "date": "2017-08-15", "store_nbr": 1, "item_nbr": 96995, "unit_sales": 6.0, "onpromotion": False}]
    ).to_csv(tmp_path / "train.csv", index=False)
    pd.DataFrame(
        [{"item_nbr": 96995, "family": "GROCERY I", "class": 1093, "perishable": 0}]
    ).to_csv(tmp_path / "items.csv", index=False)

    cfg = Settings(database_url="", raw_data_dir=tmp_path)
    summary = run_etl_pipeline(
        settings=cfg,
        m5_max_series=2,
        m5_window_days=1,
        favorita_max_series=2,
        favorita_window_days=1,
        dry_run=True,
    )

    assert summary["status"] == "SUCCESS"
    assert summary["rows_loaded"] == 3
    assert set(summary["per_source"].keys()) == {"demand_forecasting", "m5", "favorita"}


def test_validate_normalized_dataframe_rejects_missing_required_column() -> None:
    incomplete = pd.DataFrame([{"date": "2024-01-01", "sku_id": "SKU-1"}])
    with pytest.raises(ValueError, match="Missing required normalized columns"):
        validate_normalized_dataframe(incomplete)


def test_run_etl_pipeline_rejects_unknown_source(tmp_path: Path) -> None:
    cfg = Settings(database_url="", raw_data_dir=tmp_path)
    with pytest.raises(ValueError, match="Unsupported ETL source"):
        run_etl_pipeline(sources=("nonexistent_source",), settings=cfg, dry_run=True)


def test_reconstruct_closing_stock_backwards_anchors_on_real_final_balance() -> None:
    inbound = np.array([0.0, 50.0, 0.0, 20.0])
    outbound = np.array([5.0, 10.0, 15.0, 5.0])
    closing = reconstruct_closing_stock_backwards(inbound, outbound, final_stock=100.0)

    assert closing[-1] == 100.0
    # Verify exact forward step consistency: closing[t] = closing[t-1] + inbound[t] - outbound[t]
    for t in range(1, len(closing)):
        assert closing[t] == pytest.approx(closing[t - 1] + inbound[t] - outbound[t])
