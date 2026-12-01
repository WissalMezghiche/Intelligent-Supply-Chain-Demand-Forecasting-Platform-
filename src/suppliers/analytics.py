"""Supplier performance and a transparent risk score.

Every supplier, purchase order and reliability score in sample mode is synthetic.
The measures below are calculated from those simulated purchase orders. They are
not the delivery performance of a real company.

Risk score, 0 to 100, higher means more risk:

- (1 - on-time delivery rate) * 40
- min(30, max(average delay days, 0) * 3)
- (1 - supplier reliability attribute) * 30

On-time rate and delay use delivered purchase orders only. With fewer than three
delivered orders, the on-time component uses the supplier reliability attribute
instead of the measured rate, and the report says so.

Bands: 0-25 LOW, 26-50 MEDIUM, 51-75 HIGH, 76-100 CRITICAL.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

from src.common.config import Settings
from src.common.exceptions import DataNotAvailableError
from src.common.logging import get_logger

logger = get_logger(__name__)


def run_supplier_analytics(settings: Settings) -> dict[str, Any]:
    """Score suppliers and flag single-source, volatile and thin-inventory situations."""
    performance_path = settings.resolve("gold") / "supplier_performance.parquet"
    links_path = settings.resolve("silver") / "product_suppliers.parquet"
    sales_path = settings.resolve("silver") / "sales.parquet"
    risk_path = settings.resolve("gold") / "inventory_position.parquet"
    if not performance_path.exists():
        raise DataNotAvailableError("supplier_performance is missing. Run the gold pipeline first.")
    performance = pd.read_parquet(performance_path)
    scored = score_suppliers(performance)
    flags = {
        "single_source_products": single_source_products(pd.read_parquet(links_path)),
        "volatile_products": volatile_products(pd.read_parquet(sales_path)),
        "warehouses_with_insufficient_inventory": thin_warehouses(pd.read_parquet(risk_path))
        if risk_path.exists()
        else [],
        "data_origin": "synthetic" if settings.data_source == "sample" else "synthetic_overlay_on_source_sales",
    }
    gold = settings.resolve("gold")
    scored.to_parquet(gold / "supplier_risk.parquet", index=False)
    report = {
        "suppliers": int(len(scored)),
        "risk_counts": scored["supplier_risk_level"].value_counts().to_dict() if not scored.empty else {},
        "single_source_products": int(len(flags["single_source_products"])),
        "volatile_products": int(len(flags["volatile_products"])),
        "thin_warehouses": int(len(flags["warehouses_with_insufficient_inventory"])),
        "data_origin": flags["data_origin"],
    }
    destination = settings.resolve("reports") / "supplier_analytics.json"
    payload = {"summary": report, "flags": flags}
    destination.write_text(json.dumps(payload, indent=2, default=_json_default), encoding="utf-8")
    logger.info("Supplier analytics suppliers=%s", report["suppliers"])
    return report


def score_suppliers(performance: pd.DataFrame) -> pd.DataFrame:
    frame = performance.copy()
    measured = frame["on_time_delivery_rate"]
    enough_history = frame["purchase_order_count"].fillna(0) >= 3
    on_time = measured.where(enough_history, frame["reliability_score"])
    on_time = on_time.fillna(frame["reliability_score"]).clip(0, 1)
    delay = frame["average_delay_days"].fillna(0).clip(lower=0)
    reliability = frame["reliability_score"].fillna(1).clip(0, 1)
    score = (1 - on_time) * 40 + np.minimum(30, delay * 3) + (1 - reliability) * 30
    frame["on_time_component_source"] = np.where(enough_history, "measured_purchase_orders", "reliability_attribute")
    frame["supplier_risk_score"] = score.clip(0, 100).round(2)
    frame["supplier_risk_level"] = frame["supplier_risk_score"].map(_band)
    frame["data_origin"] = "synthetic"
    return frame


def single_source_products(links: pd.DataFrame) -> list[dict[str, Any]]:
    counts = links.groupby("product_id")["supplier_id"].nunique()
    single = counts[counts <= 1]
    return [{"product_id": product_id, "supplier_count": int(count)} for product_id, count in single.items()]


def volatile_products(sales: pd.DataFrame, threshold: float = 0.75) -> list[dict[str, Any]]:
    """Flag series whose 28-day coefficient of variation is at least the threshold."""
    recent_end = pd.to_datetime(sales["date"]).max()
    recent = sales.loc[pd.to_datetime(sales["date"]) >= recent_end - pd.Timedelta(days=27)]
    grouped = recent.groupby(["item_id", "store_id"])["sales"]
    stats = grouped.agg(["mean", "std"]).reset_index()
    stats["coefficient_of_variation"] = np.where(stats["mean"] > 1e-9, stats["std"] / stats["mean"], np.nan)
    flagged = stats.loc[stats["coefficient_of_variation"] >= threshold].sort_values(
        "coefficient_of_variation", ascending=False
    )
    return flagged.head(50).to_dict(orient="records")


def thin_warehouses(position: pd.DataFrame) -> list[dict[str, Any]]:
    if position.empty:
        return []
    rows = []
    for warehouse_id, group in position.groupby("warehouse_id"):
        critical = int((group["risk_level"] == "CRITICAL").sum())
        high = int(group["risk_level"].isin(["HIGH", "CRITICAL"]).sum())
        share = high / max(len(group), 1)
        if critical > 0 or share >= 0.25:
            rows.append(
                {
                    "warehouse_id": warehouse_id,
                    "warehouse_name": group["warehouse_name"].iloc[0],
                    "sku_count": int(len(group)),
                    "high_or_critical": high,
                    "critical": critical,
                    "share": round(share, 3),
                }
            )
    return rows


def _band(score: float) -> str:
    if score <= 25:
        return "LOW"
    if score <= 50:
        return "MEDIUM"
    if score <= 75:
        return "HIGH"
    return "CRITICAL"


def _json_default(value: object) -> object:
    if isinstance(value, (np.floating, float)):
        number = float(value)
        if np.isnan(number):
            return None
        return number
    if isinstance(value, (np.integer,)):
        return int(value)
    return str(value)
