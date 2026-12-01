"""Optional loader for the Kaggle M5 Forecasting Accuracy files.

The loader never reads the full wide sales file into a pandas frame. DuckDB selects
a reproducible subset of series, and only that subset is unpivoted.

Official source: https://www.kaggle.com/competitions/m5-forecasting-accuracy
Place these files in data/raw/m5/:
- sales_train_validation.csv
- calendar.csv
- sell_prices.csv

M5 does not contain suppliers, purchase orders or warehouse inventory. After the
sales extract is built, the platform generates a clearly labeled synthetic
operational overlay keyed by the M5 item_id and store_id values.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from src.common.config import Settings
from src.common.exceptions import DataIngestionError
from src.common.logging import get_logger
from src.ingestion.synthetic_generator import generate_operational_overlay

logger = get_logger(__name__)

ID_COLUMNS = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]


def ingest_m5(settings: Settings, max_series: int | None = None) -> dict[str, Any]:
    """Standardize a reproducible M5 subset and attach synthetic operations data."""
    raw_dir = settings.resolve("raw_m5")
    sales_path = raw_dir / "sales_train_validation.csv"
    calendar_path = raw_dir / "calendar.csv"
    prices_path = raw_dir / "sell_prices.csv"
    missing = [path.name for path in (sales_path, calendar_path, prices_path) if not path.exists()]
    if missing:
        raise DataIngestionError(
            "M5 files are missing from data/raw/m5/: "
            + ", ".join(missing)
            + ". Download them from https://www.kaggle.com/competitions/m5-forecasting-accuracy "
            + "or run `python -m src.cli generate` to use the synthetic sample."
        )

    limit = int(max_series or settings.profile.max_series)
    if limit <= 0:
        raise DataIngestionError("max_series must be positive")

    prepared = settings.project_root / "data" / "raw" / "prepared"
    prepared.mkdir(parents=True, exist_ok=True)
    sales, calendar, prices = _extract_subset(sales_path, calendar_path, prices_path, limit)
    sales.to_csv(prepared / "sales.csv", index=False)
    calendar.to_csv(prepared / "calendar.csv", index=False)
    prices.to_csv(prepared / "prices.csv", index=False)
    series_count = int(sales.groupby(["item_id", "store_id"]).ngroups)
    logger.info("M5 subset series=%s sales_rows=%s", series_count, len(sales))

    attributes = (
        sales.groupby(["item_id", "dept_id", "cat_id"], as_index=False)["sales"]
        .size()
        .drop(columns="size")
    )
    median_price = prices.groupby("item_id")["sell_price"].median()
    attributes["selling_price"] = attributes["item_id"].map(median_price).fillna(5.0)
    as_of = pd.Timestamp(sales["date"].max())
    generate_operational_overlay(settings, sales, attributes, as_of)
    return {
        "series": int(sales.groupby(["item_id", "store_id"]).ngroups),
        "sales_rows": int(len(sales)),
        "start_date": str(pd.Timestamp(sales["date"].min()).date()),
        "end_date": str(as_of.date()),
        "prepared_dir": str(prepared),
        "operational_data": "synthetic overlay keyed by M5 identifiers",
    }


def _extract_subset(
    sales_path: Path,
    calendar_path: Path,
    prices_path: Path,
    limit: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    con = duckdb.connect()
    try:
        con.execute(
            """
            CREATE TEMP TABLE selected_ids AS
            SELECT id
            FROM read_csv_auto(?, header=true, all_varchar=true)
            ORDER BY hash(id)
            LIMIT ?
            """,
            [str(sales_path), limit],
        )
        wide = con.execute(
            """
            SELECT *
            FROM read_csv_auto(?, header=true)
            WHERE id IN (SELECT id FROM selected_ids)
            """,
            [str(sales_path)],
        ).df()
        calendar_raw = con.execute(
            "SELECT * FROM read_csv_auto(?, header=true)",
            [str(calendar_path)],
        ).df()
    finally:
        con.close()

    missing_ids = [column for column in ID_COLUMNS if column not in wide.columns]
    if missing_ids:
        raise DataIngestionError(f"M5 sales file is missing columns: {missing_ids}")
    day_columns = [column for column in wide.columns if str(column).startswith("d_")]
    if not day_columns:
        raise DataIngestionError("M5 sales file has no d_* day columns")

    long = wide.melt(id_vars=ID_COLUMNS, value_vars=day_columns, var_name="d", value_name="sales")
    long["sales"] = pd.to_numeric(long["sales"], errors="coerce").fillna(0)

    calendar = _standard_calendar(calendar_raw)
    if "d" not in calendar_raw.columns or "date" not in calendar_raw.columns:
        raise DataIngestionError("M5 calendar.csv must contain date and d columns")
    calendar_key = calendar_raw[["d", "date", "wm_yr_wk"]].copy()
    calendar_key["date"] = pd.to_datetime(calendar_key["date"], errors="coerce")
    sales = long.merge(calendar_key, on="d", how="left")
    if sales["date"].isna().any():
        raise DataIngestionError("Some M5 day keys did not match calendar.csv")

    con = duckdb.connect()
    try:
        con.register("selected_items", sales[["item_id", "store_id"]].drop_duplicates())
        price_raw = con.execute(
            """
            SELECT p.store_id, p.item_id, p.wm_yr_wk, p.sell_price
            FROM read_csv_auto(?, header=true) p
            SEMI JOIN selected_items s
              ON p.item_id = s.item_id AND p.store_id = s.store_id
            """,
            [str(prices_path)],
        ).df()
    finally:
        con.close()

    prices = sales[["item_id", "store_id", "date", "wm_yr_wk"]].merge(
        price_raw,
        on=["item_id", "store_id", "wm_yr_wk"],
        how="left",
    )
    prices["sell_price"] = pd.to_numeric(prices["sell_price"], errors="coerce")
    prices = prices.sort_values(["item_id", "store_id", "date"])
    prices["sell_price"] = prices.groupby(["item_id", "store_id"])["sell_price"].ffill().bfill()
    prices = prices.dropna(subset=["sell_price"])[["item_id", "store_id", "date", "sell_price"]]
    prices["data_origin"] = "m5"

    sales = sales[["item_id", "dept_id", "cat_id", "store_id", "state_id", "date", "sales"]].copy()
    sales["data_origin"] = "m5"
    calendar = calendar.copy()
    calendar["data_origin"] = "m5"
    return sales, calendar, prices


def _standard_calendar(calendar_raw: pd.DataFrame) -> pd.DataFrame:
    required = {"date", "weekday", "wday", "month", "year"}
    missing = required - set(calendar_raw.columns)
    if missing:
        raise DataIngestionError(f"M5 calendar.csv is missing columns: {sorted(missing)}")
    frame = pd.DataFrame(
        {
            "date": pd.to_datetime(calendar_raw["date"], errors="coerce"),
            "weekday": calendar_raw["weekday"],
            "wday": pd.to_numeric(calendar_raw["wday"], errors="coerce"),
            "month": pd.to_numeric(calendar_raw["month"], errors="coerce"),
            "year": pd.to_numeric(calendar_raw["year"], errors="coerce"),
            "event_name": calendar_raw["event_name_1"] if "event_name_1" in calendar_raw.columns else None,
            "event_type": calendar_raw["event_type_1"] if "event_type_1" in calendar_raw.columns else None,
        }
    )
    return frame.dropna(subset=["date"]).drop_duplicates("date")
