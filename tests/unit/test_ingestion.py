"""Ingestion, validation and a tiny medallion run."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.ingestion.m5_loader import _extract_subset
from src.ingestion.retail_loader import ingest_uci
from src.ingestion.synthetic_generator import generate_sample_dataset
from src.processing.bronze import run_bronze
from src.processing.gold import run_gold
from src.processing.silver import complete_sales_panel, run_silver
from src.processing.validation import drop_duplicate_keys
from tests.conftest import isolated_settings


def test_sample_generation_is_reproducible(tmp_path):
    first = isolated_settings(tmp_path / "a")
    second = isolated_settings(tmp_path / "b")
    generate_sample_dataset(first)
    generate_sample_dataset(second)
    left = pd.read_csv(first.resolve("raw_sample") / "sales.csv")
    right = pd.read_csv(second.resolve("raw_sample") / "sales.csv")
    pd.testing.assert_frame_equal(left, right)
    note = (first.resolve("synthetic") / "SYNTHETIC_DATA.md").read_text(encoding="utf-8")
    assert "synthetic" in note.lower()
    assert "not the Kaggle M5" in note


def test_duplicate_keys_keep_the_last_row():
    frame = pd.DataFrame(
        {
            "item_id": ["A", "A"],
            "store_id": ["S", "S"],
            "date": ["2024-01-01", "2024-01-01"],
            "sales": [1, 5],
        }
    )
    cleaned, removed = drop_duplicate_keys(frame, "sales")
    assert removed == 1
    assert cleaned.iloc[0]["sales"] == 5


def test_missing_sales_dates_are_filled_with_zero():
    frame = pd.DataFrame(
        {
            "item_id": ["A", "A"],
            "store_id": ["S", "S"],
            "dept_id": ["D", "D"],
            "cat_id": ["C", "C"],
            "state_id": ["DE", "DE"],
            "date": pd.to_datetime(["2024-01-01", "2024-01-03"]),
            "sales": [2.0, 4.0],
            "data_origin": ["synthetic_sample", "synthetic_sample"],
        }
    )
    completed, filled = complete_sales_panel(frame)
    assert filled == 1
    assert completed["sales"].tolist() == [2.0, 0.0, 4.0]


def test_bronze_silver_gold_on_sample(tmp_path):
    settings = isolated_settings(tmp_path)
    generate_sample_dataset(settings)
    first = run_bronze(settings, force=True)
    second = run_bronze(settings, force=False)
    assert first["sales"]["skipped"] is False
    assert second["sales"]["skipped"] is True
    quality = run_silver(settings)
    assert quality["passed"] is True
    assert quality["tables"]["sales"]["rows_out"] > 0
    gold = run_gold(settings)
    assert gold["daily_sales"]["rows"] > 0
    assert (settings.resolve("gold") / "supplier_performance.parquet").exists()


def test_m5_subset_unpivots_without_loading_a_wide_frame_of_all_series(tmp_path: Path):
    raw = tmp_path / "m5"
    raw.mkdir()
    pd.DataFrame(
        {
            "id": ["h1", "h2"],
            "item_id": ["FOODS_1_001", "FOODS_1_002"],
            "dept_id": ["FOODS_1", "FOODS_1"],
            "cat_id": ["FOODS", "FOODS"],
            "store_id": ["CA_1", "CA_1"],
            "state_id": ["CA", "CA"],
            "d_1": [1, 5],
            "d_2": [2, 6],
        }
    ).to_csv(raw / "sales_train_validation.csv", index=False)
    pd.DataFrame(
        {
            "date": ["2024-01-01", "2024-01-02"],
            "wm_yr_wk": [11400, 11400],
            "weekday": ["Monday", "Tuesday"],
            "wday": [1, 2],
            "month": [1, 1],
            "year": [2024, 2024],
            "d": ["d_1", "d_2"],
            "event_name_1": [None, "NewYear"],
            "event_type_1": [None, "Holiday"],
        }
    ).to_csv(raw / "calendar.csv", index=False)
    pd.DataFrame(
        {
            "store_id": ["CA_1", "CA_1"],
            "item_id": ["FOODS_1_001", "FOODS_1_002"],
            "wm_yr_wk": [11400, 11400],
            "sell_price": [2.5, 3.5],
        }
    ).to_csv(raw / "sell_prices.csv", index=False)
    sales, _calendar, prices = _extract_subset(
        raw / "sales_train_validation.csv",
        raw / "calendar.csv",
        raw / "sell_prices.csv",
        limit=1,
    )
    assert sales["item_id"].nunique() == 1
    assert len(sales) == 2
    assert set(prices["item_id"]) == set(sales["item_id"])


def test_missing_uci_file_is_skipped(tmp_path):
    settings = isolated_settings(tmp_path)
    result = ingest_uci(settings)
    assert result["status"] == "skipped"
