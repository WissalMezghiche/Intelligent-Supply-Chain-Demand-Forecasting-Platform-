"""Build inventory positions, stockout risk and reorder-point recommendations."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

from src.common.config import Settings
from src.common.exceptions import DataNotAvailableError
from src.common.logging import get_logger
from src.inventory.metrics import inventory_turnover
from src.inventory.replenishment import order_up_to_quantity, review_period_demand
from src.inventory.safety_stock import expected_lead_time_demand, reorder_point, safety_stock
from src.inventory.stockout_risk import classify_risk, is_overstock, project_coverage

logger = get_logger(__name__)


def run_inventory(settings: Settings, lead_time_delta_days: int = 0) -> dict[str, Any]:
    """Calculate inventory metrics from silver stock and the gold forecast."""
    required = {
        "forecasts": settings.resolve("gold") / "forecasts.parquet",
        "inventory": settings.resolve("silver") / "inventory.parquet",
        "products": settings.resolve("silver") / "products.parquet",
        "warehouses": settings.resolve("silver") / "warehouses.parquet",
        "suppliers": settings.resolve("silver") / "suppliers.parquet",
        "product_suppliers": settings.resolve("silver") / "product_suppliers.parquet",
        "purchase_orders": settings.resolve("silver") / "purchase_orders.parquet",
        "sales": settings.resolve("silver") / "sales.parquet",
    }
    missing = [name for name, path in required.items() if not path.exists()]
    if missing:
        raise DataNotAvailableError(
            "Inventory intelligence is missing inputs: "
            + ", ".join(missing)
            + ". Run `python -m src.cli all`."
        )
    tables = {name: pd.read_parquet(path) for name, path in required.items()}
    position = build_inventory_position(settings, tables, lead_time_delta_days=lead_time_delta_days)
    recommendations = build_reorder_recommendations(settings, position)
    gold = settings.resolve("gold")
    position.to_parquet(gold / "inventory_position.parquet", index=False)
    recommendations.to_parquet(gold / "recommendations.parquet", index=False)
    summary = {
        "rows": int(len(position)),
        "risk_counts": position["risk_level"].value_counts().to_dict() if not position.empty else {},
        "overstock_count": int(position["overstock"].sum()) if not position.empty else 0,
        "recommendations": int((recommendations["recommended_quantity"] > 0).sum()) if not recommendations.empty else 0,
        "lead_time_delta_days": lead_time_delta_days,
        "method": "reorder_point",
    }
    destination = settings.resolve("reports") / "inventory_summary.json"
    destination.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Inventory rows=%s risks=%s", summary["rows"], summary["risk_counts"])
    return summary


def build_inventory_position(
    settings: Settings,
    tables: dict[str, pd.DataFrame],
    lead_time_delta_days: int = 0,
) -> pd.DataFrame:
    """Return one calculated row per product and warehouse."""
    inventory = _without_lineage(tables["inventory"])
    products = _without_lineage(tables["products"])
    warehouses = _without_lineage(tables["warehouses"])
    suppliers = _without_lineage(tables["suppliers"])
    links = _without_lineage(tables["product_suppliers"])
    orders = _without_lineage(tables["purchase_orders"])
    sales = _without_lineage(tables["sales"])
    forecasts = _without_lineage(tables["forecasts"])

    sales["date"] = pd.to_datetime(sales["date"])
    forecasts["forecast_date"] = pd.to_datetime(forecasts["forecast_date"])
    orders["expected_delivery_date"] = pd.to_datetime(orders["expected_delivery_date"])
    as_of = pd.Timestamp(sales["date"].max())
    history = sales.loc[sales["date"] >= as_of - pd.Timedelta(days=55)]
    grouped = history.groupby(["item_id", "store_id"])["sales"]
    history_stats = grouped.agg(["mean", "std"]).reset_index()
    history_stats.columns = ["item_id", "store_id", "historical_average_demand", "historical_demand_std"]
    history_stats["historical_demand_std"] = history_stats["historical_demand_std"].fillna(0.0)
    primary = links.loc[links["is_primary"]].drop_duplicates("product_id")
    open_orders = orders.loc[orders["order_status"].astype(str) == "OPEN"].copy()
    pipeline = (
        open_orders.groupby(["product_id", "warehouse_id"])["order_quantity"].sum().rename("pipeline_stock").reset_index()
    )

    frame = inventory.merge(products, on="product_id", how="left")
    frame = frame.merge(warehouses, on="warehouse_id", how="left")
    frame = frame.merge(primary[["product_id", "supplier_id"]], on="product_id", how="left")
    frame = frame.merge(suppliers, on="supplier_id", how="left")
    frame = frame.merge(pipeline, on=["product_id", "warehouse_id"], how="left")
    frame["pipeline_stock"] = frame["pipeline_stock"].fillna(0.0)
    frame["average_lead_time_days"] = frame["average_lead_time_days"].fillna(7)
    frame["reliability_score"] = frame["reliability_score"].fillna(1.0)
    frame["minimum_order_value"] = frame["minimum_order_value"].fillna(0.0)
    frame["capacity_units"] = frame["capacity_units"].fillna(0.0)
    frame["supplier_id"] = frame["supplier_id"].fillna("UNASSIGNED")
    frame["supplier_name"] = frame["supplier_name"].fillna("Unassigned supplier")
    frame["active_status"] = frame["active_status"].fillna(True)
    frame["minimum_order_quantity"] = frame["minimum_order_quantity"].fillna(1)
    frame = frame.merge(
        history_stats,
        left_on=["product_id", "store_id"],
        right_on=["item_id", "store_id"],
        how="left",
    )
    frame["historical_average_demand"] = frame["historical_average_demand"].fillna(0.0)
    frame["historical_demand_std"] = frame["historical_demand_std"].fillna(0.0)

    forecast_groups = {
        key: group.sort_values("forecast_date")
        for key, group in forecasts.groupby(["product_id", "store_id"], sort=False)
    }
    arrival_groups = _arrival_index(open_orders, forecasts)

    rows: list[dict[str, Any]] = []
    for record in frame.itertuples(index=False):
        key = (record.product_id, record.store_id)
        group = forecast_groups.get(key)
        if group is None or group.empty:
            daily = np.array([])
            dates: list[pd.Timestamp] = []
        else:
            daily = group["predicted_demand"].to_numpy(dtype=float)
            dates = list(pd.to_datetime(group["forecast_date"]))
        arrivals = np.zeros(len(daily))
        for index, day in enumerate(dates):
            arrivals[index] = arrival_groups.get((record.product_id, record.warehouse_id, pd.Timestamp(day).normalize()), 0.0)
        average_forecast = float(np.mean(daily)) if len(daily) else float(record.historical_average_demand)
        coverage = project_coverage(
            float(record.available_stock),
            daily,
            dates,
            arrivals,
            average_daily_demand=average_forecast,
        )
        lead = float(record.average_lead_time_days) + lead_time_delta_days
        lead = max(lead, 0.0)
        std = float(record.historical_demand_std)
        calculated_safety = safety_stock(std, lead, settings.service_level_z)
        lead_demand = expected_lead_time_demand(daily, lead)
        if len(daily) == 0:
            lead_demand = float(record.historical_average_demand) * lead
        rop = reorder_point(lead_demand, calculated_safety)
        reliability = float(record.reliability_score) if pd.notna(record.reliability_score) else 1.0
        risk = classify_risk(
            cover_days=float(coverage["cover_days"]),
            lead_time_days=lead,
            review_period_days=settings.review_period_days,
            reliability_score=reliability,
            available_stock=float(record.available_stock),
            average_daily_demand=average_forecast,
        )
        position = float(record.available_stock) + float(record.pipeline_stock)
        review_demand = review_period_demand(daily, settings.review_period_days)
        base_quantity = 0.0 if not bool(record.active_status) else order_up_to_quantity(
            position,
            rop,
            lead_demand,
            review_demand,
            calculated_safety,
            int(record.minimum_order_quantity),
        )
        margin = max(float(record.selling_price) - float(record.unit_cost), 0.0)
        penalty = max(margin, settings.stockout_penalty_per_unit)
        cover_value = coverage["cover_days"]
        rows.append(
            {
                "product_id": record.product_id,
                "product_name": record.product_name,
                "category": record.category,
                "department": record.department,
                "active_status": bool(record.active_status),
                "warehouse_id": record.warehouse_id,
                "warehouse_name": record.warehouse_name,
                "store_id": record.store_id,
                "supplier_id": record.supplier_id,
                "supplier_name": record.supplier_name,
                "current_stock": float(record.current_stock),
                "reserved_stock": float(record.reserved_stock),
                "available_stock": float(record.available_stock),
                "pipeline_stock": float(record.pipeline_stock),
                "inventory_position": position,
                "historical_average_demand": float(record.historical_average_demand),
                "forecast_daily_demand": average_forecast,
                "demand_std": std,
                "lead_time_days": lead,
                "supplier_reliability": reliability,
                "calculated_safety_stock": calculated_safety,
                "expected_lead_time_demand": lead_demand,
                "reorder_point": rop,
                "days_of_inventory": None if cover_value == float("inf") else float(cover_value),
                "expected_stockout_date": None
                if coverage["stockout_date"] is None
                else str(pd.Timestamp(coverage["stockout_date"]).date()),
                "inventory_turnover": inventory_turnover(float(record.historical_average_demand), float(record.current_stock)),
                "risk_level": risk,
                "overstock": is_overstock(
                    float(cover_value) if cover_value != float("inf") else 9999.0,
                    float(record.available_stock),
                    rop,
                ),
                "reorder_quantity": base_quantity,
                "unit_cost": float(record.unit_cost),
                "selling_price": float(record.selling_price),
                "minimum_order_quantity": int(record.minimum_order_quantity),
                "minimum_order_value": float(record.minimum_order_value),
                "storage_cost_per_unit": float(record.storage_cost_per_unit),
                "warehouse_capacity": float(record.capacity),
                "supplier_capacity": float(record.capacity_units),
                "stockout_penalty": penalty,
                "ordering_cost": float(settings.ordering_cost),
                "horizon_demand": float(np.sum(daily)) if len(daily) else 0.0,
                "demand_during_lead_time": lead_demand,
                "as_of_date": str(as_of.date()),
                "forecast_start": None if not dates else str(pd.Timestamp(dates[0]).date()),
                "forecast_end": None if not dates else str(pd.Timestamp(dates[-1]).date()),
                "model_version": None if group is None or group.empty else str(group["model_version"].iloc[0]),
                "data_origin_inventory": "synthetic",
            }
        )
    result = pd.DataFrame(rows)
    if result.empty:
        raise DataNotAvailableError("No inventory positions could be calculated")
    return result


def build_reorder_recommendations(settings: Settings, position: pd.DataFrame) -> pd.DataFrame:
    """Wrap the reorder-point quantity as an auditable recommendation table."""
    frame = position.copy()
    quantity = frame["reorder_quantity"].astype(float)
    frame["recommended_quantity"] = quantity
    frame["estimated_purchase_cost"] = quantity * frame["unit_cost"]
    frame["estimated_ordering_cost"] = np.where(quantity > 0, frame["ordering_cost"], 0.0)
    frame["estimated_cost"] = frame["estimated_purchase_cost"] + frame["estimated_ordering_cost"]
    frame["recommendation_date"] = frame["as_of_date"]
    frame["method"] = "reorder_point"
    frame["optimal"] = False
    frame["method_note"] = (
        "Order-up-to quantity from the reorder point, safety stock and review-period demand. "
        "This is not a cost-minimising mathematical optimum."
    )
    frame["recommendation_id"] = [f"REC-{index:06d}" for index in range(1, len(frame) + 1)]
    columns = [
        "recommendation_id",
        "product_id",
        "product_name",
        "category",
        "warehouse_id",
        "warehouse_name",
        "store_id",
        "supplier_id",
        "supplier_name",
        "recommended_quantity",
        "reorder_point",
        "calculated_safety_stock",
        "estimated_cost",
        "estimated_purchase_cost",
        "recommendation_date",
        "risk_level",
        "method",
        "optimal",
        "method_note",
        "unit_cost",
        "minimum_order_quantity",
        "as_of_date",
        "model_version",
    ]
    frame = frame[columns]
    frame["currency"] = settings.currency
    return frame


def _without_lineage(frame: pd.DataFrame) -> pd.DataFrame:
    """Drop ingestion columns so repeated joins do not create duplicate suffixes."""
    drop = [column for column in ("source_name", "source_path", "ingestion_timestamp", "data_origin") if column in frame.columns]
    return frame.drop(columns=drop)


def _arrival_index(open_orders: pd.DataFrame, forecasts: pd.DataFrame) -> dict[tuple[str, str, pd.Timestamp], float]:
    if open_orders.empty or forecasts.empty:
        return {}
    start = pd.Timestamp(forecasts["forecast_date"].min()).normalize()
    end = pd.Timestamp(forecasts["forecast_date"].max()).normalize()
    indexed: dict[tuple[str, str, pd.Timestamp], float] = {}
    for record in open_orders.itertuples(index=False):
        day = pd.Timestamp(record.expected_delivery_date).normalize()
        if day < start or day > end:
            continue
        key = (str(record.product_id), str(record.warehouse_id), day)
        indexed[key] = indexed.get(key, 0.0) + float(record.order_quantity)
    return indexed
