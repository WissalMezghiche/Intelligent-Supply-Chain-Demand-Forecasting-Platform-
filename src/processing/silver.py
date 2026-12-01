"""Silver layer: types, duplicates, domain rules, referential checks and a dense sales panel."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd

from src.common.config import Settings
from src.common.exceptions import DataValidationError
from src.common.logging import get_logger
from src.processing.validation import (
    TableQuality,
    coerce_types,
    drop_duplicate_keys,
    null_violations,
    require_columns,
)

logger = get_logger(__name__)

TABLE_ORDER = (
    "calendar",
    "products",
    "warehouses",
    "suppliers",
    "product_suppliers",
    "prices",
    "sales",
    "inventory",
    "purchase_orders",
)


def run_silver(settings: Settings) -> dict[str, Any]:
    """Clean every bronze table and write Parquet plus a quality report."""
    settings.ensure_directories()
    bronze = settings.resolve("bronze")
    silver = settings.resolve("silver")
    frames: dict[str, pd.DataFrame] = {}
    qualities: dict[str, Any] = {}
    for name in TABLE_ORDER:
        path = bronze / f"{name}.parquet"
        if not path.exists():
            raise DataValidationError(f"Bronze table '{name}' is missing at {path}")
        raw = pd.read_parquet(path)
        quality = TableQuality(table=name, rows_in=int(len(raw)))
        cleaned = _clean_table(name, raw, frames, quality)
        cleaned.to_parquet(silver / f"{name}.parquet", index=False)
        quality.rows_out = int(len(cleaned))
        qualities[name] = quality.as_dict()
        frames[name] = cleaned
        logger.info(
            "Silver %s rows_in=%s rows_out=%s duplicates=%s invalid=%s",
            name,
            quality.rows_in,
            quality.rows_out,
            quality.duplicates_removed,
            quality.invalid_removed,
        )
    report = {"tables": qualities, "passed": True}
    destination = settings.resolve("reports") / "data_quality.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _clean_table(
    name: str,
    raw: pd.DataFrame,
    previous: dict[str, pd.DataFrame],
    quality: TableQuality,
) -> pd.DataFrame:
    require_columns(raw, name)
    frame = coerce_types(raw, name)
    invalid = null_violations(frame, name)
    quality.invalid_removed += int(invalid.sum())
    if invalid.any():
        quality.issues.append(f"Removed {int(invalid.sum())} rows with missing required values")
    frame = frame.loc[~invalid].copy()
    frame = _domain_rules(name, frame, quality)
    frame, removed = drop_duplicate_keys(frame, name)
    quality.duplicates_removed += removed
    if removed:
        quality.issues.append(f"Removed {removed} duplicate business keys")
    frame = _referential(name, frame, previous, quality)
    if name == "sales":
        frame, filled = complete_sales_panel(frame)
        quality.missing_dates_filled += filled
        if filled:
            quality.issues.append(f"Filled {filled} missing sales dates with zero demand")
    if name == "prices":
        frame = _fill_prices(frame)
    if frame.empty:
        raise DataValidationError(f"Silver table '{name}' has no rows after validation")
    return frame.reset_index(drop=True)


def _domain_rules(name: str, frame: pd.DataFrame, quality: TableQuality) -> pd.DataFrame:
    if name == "sales":
        bad = frame["sales"] < 0
        quality.invalid_removed += int(bad.sum())
        if bad.any():
            quality.issues.append(f"Removed {int(bad.sum())} negative sales rows")
        frame = frame.loc[~bad].copy()
        frame["sales"] = frame["sales"].astype(float)
    elif name == "prices":
        bad = frame["sell_price"] <= 0
        quality.invalid_removed += int(bad.sum())
        frame = frame.loc[~bad].copy()
    elif name == "inventory":
        bad = (frame["current_stock"] < 0) | (frame["reserved_stock"] < 0)
        quality.invalid_removed += int(bad.sum())
        frame = frame.loc[~bad].copy()
        over_reserved = frame["reserved_stock"] > frame["current_stock"]
        if over_reserved.any():
            quality.issues.append(f"Capped reserved stock on {int(over_reserved.sum())} rows")
            frame.loc[over_reserved, "reserved_stock"] = frame.loc[over_reserved, "current_stock"]
        frame["available_stock"] = frame["current_stock"] - frame["reserved_stock"]
    elif name == "purchase_orders":
        bad_dates = frame["expected_delivery_date"] < frame["order_date"]
        bad_actual = frame["actual_delivery_date"].notna() & (frame["actual_delivery_date"] < frame["order_date"])
        bad_qty = frame["order_quantity"] <= 0
        bad_status = ~frame["order_status"].isin(["OPEN", "DELIVERED", "LATE", "CANCELLED"])
        bad = bad_dates | bad_actual | bad_qty | bad_status
        quality.invalid_removed += int(bad.sum())
        if bad.any():
            quality.issues.append(f"Removed {int(bad.sum())} invalid purchase orders")
        frame = frame.loc[~bad].copy()
    elif name == "suppliers":
        bad = ~frame["reliability_score"].between(0, 1) | (frame["average_lead_time_days"] < 0)
        quality.invalid_removed += int(bad.sum())
        frame = frame.loc[~bad].copy()
    elif name == "products":
        bad = (frame["unit_cost"] < 0) | (frame["selling_price"] <= 0) | (frame["minimum_order_quantity"] < 1)
        quality.invalid_removed += int(bad.sum())
        frame = frame.loc[~bad].copy()
    return frame


def _referential(
    name: str,
    frame: pd.DataFrame,
    previous: dict[str, pd.DataFrame],
    quality: TableQuality,
) -> pd.DataFrame:
    checks: list[tuple[str, str, str]] = []
    if name == "sales":
        checks = [("item_id", "products", "product_id"), ("store_id", "warehouses", "store_id")]
    elif name == "prices":
        checks = [("item_id", "products", "product_id"), ("store_id", "warehouses", "store_id")]
    elif name == "inventory":
        checks = [("product_id", "products", "product_id"), ("warehouse_id", "warehouses", "warehouse_id")]
    elif name == "purchase_orders":
        checks = [
            ("supplier_id", "suppliers", "supplier_id"),
            ("product_id", "products", "product_id"),
            ("warehouse_id", "warehouses", "warehouse_id"),
        ]
    elif name == "product_suppliers":
        checks = [("product_id", "products", "product_id"), ("supplier_id", "suppliers", "supplier_id")]
    for column, parent_name, parent_column in checks:
        parent = previous[parent_name]
        valid = set(parent[parent_column].astype(str))
        mask = frame[column].astype(str).isin(valid)
        removed = int((~mask).sum())
        if removed:
            quality.invalid_removed += removed
            quality.issues.append(f"Removed {removed} rows whose {column} is missing from {parent_name}")
            frame = frame.loc[mask].copy()
    return frame


def complete_sales_panel(sales: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Insert missing dates inside each series history and set demand to zero.

    Dates before the first observation or after the last observation are not invented.
    A missing day inside the observed span is treated as zero demand so lag features
    stay on a daily grid. The filled row count is returned and logged by the caller.
    """
    pieces: list[pd.DataFrame] = []
    filled = 0
    grouping = sales.groupby(["item_id", "store_id"], sort=False)
    for (_, _), group in grouping:
        ordered = group.sort_values("date")
        start = ordered["date"].min()
        end = ordered["date"].max()
        full_index = pd.date_range(start, end, freq="D")
        indexed = ordered.drop_duplicates("date").set_index("date").reindex(full_index)
        missing = int(indexed["sales"].isna().sum())
        filled += missing
        indexed["sales"] = indexed["sales"].fillna(0.0)
        for column in ("item_id", "store_id", "dept_id", "cat_id", "state_id", "data_origin"):
            if column in indexed.columns:
                indexed[column] = indexed[column].ffill().bfill()
        indexed.index.name = "date"
        pieces.append(indexed.reset_index())
    if not pieces:
        return sales, 0
    return pd.concat(pieces, ignore_index=True), filled


def _fill_prices(prices: pd.DataFrame) -> pd.DataFrame:
    ordered = prices.sort_values(["item_id", "store_id", "date"]).copy()
    ordered["sell_price"] = ordered.groupby(["item_id", "store_id"])["sell_price"].ffill().bfill()
    return ordered
