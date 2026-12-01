"""Compare the current policy, a reorder-point policy and the optimised policy."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

from src.common.config import Settings
from src.common.exceptions import DataNotAvailableError
from src.common.logging import get_logger
from src.optimization.optimizer import optimize_replenishment

logger = get_logger(__name__)


def run_optimization(settings: Settings, scenario: dict[str, Any] | None = None, save: bool = True) -> dict[str, Any]:
    """Optimise replenishment and simulate three inventory policies."""
    position_path = settings.resolve("gold") / "inventory_position.parquet"
    forecast_path = settings.resolve("gold") / "forecasts.parquet"
    orders_path = settings.resolve("silver") / "purchase_orders.parquet"
    if not position_path.exists() or not forecast_path.exists():
        raise DataNotAvailableError("Optimization requires inventory positions and forecasts. Run inventory first.")
    scenario = scenario or {}
    position = pd.read_parquet(position_path)
    forecasts = pd.read_parquet(forecast_path)
    purchase_orders = pd.read_parquet(orders_path) if orders_path.exists() else pd.DataFrame()
    budget = float(scenario.get("procurement_budget", settings.procurement_budget))
    horizon = int(settings.forecast_horizon)
    position = position.copy()
    position["horizon_days"] = horizon
    if "lead_time_delta_days" in scenario:
        position["lead_time_days"] = (position["lead_time_days"] + float(scenario["lead_time_delta_days"])).clip(lower=0)
    if scenario.get("stockout_penalty_per_unit") is not None:
        position["stockout_penalty"] = float(scenario["stockout_penalty_per_unit"])
    if scenario.get("holding_cost_per_unit_day") is not None:
        position["storage_cost_per_unit"] = float(scenario["holding_cost_per_unit_day"])

    warehouse_load = position.groupby("warehouse_id")["current_stock"].sum()
    warehouse_capacity = {
        str(row.warehouse_id): max(0.0, float(row.warehouse_capacity) - float(warehouse_load.get(row.warehouse_id, 0.0)))
        for row in position.drop_duplicates("warehouse_id").itertuples(index=False)
    }
    supplier_capacity = {
        str(row.supplier_id): float(row.supplier_capacity)
        for row in position.drop_duplicates("supplier_id").itertuples(index=False)
        if pd.notna(row.supplier_id)
    }
    solution = optimize_replenishment(
        position,
        budget=budget,
        warehouse_capacity=warehouse_capacity,
        supplier_capacity=supplier_capacity,
        time_limit_seconds=float(scenario.get("time_limit_seconds", settings.profile.optimizer_time_limit_seconds)),
    )
    recommendations = _recommendation_table(position, solution, settings)
    comparison = compare_policies(position, forecasts, purchase_orders, solution, horizon)
    result = {
        "method": solution["method"],
        "optimal": solution["optimal"],
        "status": solution["status"],
        "note": solution.get("note"),
        "budget": budget,
        "currency": settings.currency,
        "total_operational_cost": solution["total_operational_cost"],
        "total_purchase_cost": solution["total_purchase_cost"],
        "ordering_cost": solution["ordering_cost"],
        "holding_cost": solution["holding_cost"],
        "stockout_cost": solution["stockout_cost"],
        "order_lines": solution["order_lines"],
        "policy_comparison": comparison,
        "recommendations": int((recommendations["recommended_quantity"] > 0).sum()),
    }
    if save:
        gold = settings.resolve("gold")
        recommendations.to_parquet(gold / "recommendations.parquet", index=False)
        recommendations.to_parquet(gold / "replenishment_analysis.parquet", index=False)
        destination = settings.resolve("reports") / "optimization.json"
        destination.write_text(json.dumps(result, indent=2), encoding="utf-8")
        (settings.resolve("reports") / "policy_comparison.json").write_text(
            json.dumps(comparison, indent=2),
            encoding="utf-8",
        )
        logger.info(
            "Optimization method=%s optimal=%s order_lines=%s",
            solution["method"],
            solution["optimal"],
            solution["order_lines"],
        )
    result["recommendation_rows"] = recommendations
    return result


def compare_policies(
    position: pd.DataFrame,
    forecasts: pd.DataFrame,
    purchase_orders: pd.DataFrame,
    solution: dict[str, Any],
    horizon: int,
) -> list[dict[str, Any]]:
    """Simulate current, reorder-point and optimised replenishment on the same forecast."""
    optimized = {
        (order["product_id"], order["warehouse_id"]): int(order["order_quantity"])
        for order in solution["orders"]
    }
    summaries = {
        "current_policy": _empty_summary("current_policy"),
        "reorder_point_policy": _empty_summary("reorder_point_policy"),
        "optimized_policy": _empty_summary("optimized_policy"),
    }
    forecast_groups = {
        (product_id, store_id): group.sort_values("forecast_date")
        for (product_id, store_id), group in forecasts.groupby(["product_id", "store_id"], sort=False)
    }
    for record in position.itertuples(index=False):
        group = forecast_groups.get((record.product_id, record.store_id))
        if group is None:
            continue
        demand = group["predicted_demand"].head(horizon).to_numpy(dtype=float)
        dates = list(pd.to_datetime(group["forecast_date"]).head(len(demand)))
        open_arrivals = _open_arrivals(purchase_orders, record.product_id, record.warehouse_id, dates)
        policies = {
            "current_policy": open_arrivals,
            "reorder_point_policy": _with_new_order(
                open_arrivals, dates, int(round(record.reorder_quantity)), int(round(record.lead_time_days))
            ),
            "optimized_policy": _with_new_order(
                open_arrivals,
                dates,
                optimized.get((record.product_id, record.warehouse_id), 0),
                int(round(record.lead_time_days)),
            ),
        }
        order_flags = {
            "current_policy": 0,
            "reorder_point_policy": int(record.reorder_quantity > 0),
            "optimized_policy": int(optimized.get((record.product_id, record.warehouse_id), 0) > 0),
        }
        quantities = {
            "current_policy": 0,
            "reorder_point_policy": float(record.reorder_quantity),
            "optimized_policy": float(optimized.get((record.product_id, record.warehouse_id), 0)),
        }
        for name, arrivals in policies.items():
            outcome = simulate_inventory(
                opening_stock=float(record.available_stock),
                demand=demand,
                arrivals=arrivals,
                holding_cost_per_day=float(record.storage_cost_per_unit),
                stockout_penalty=float(record.stockout_penalty),
            )
            bucket = summaries[name]
            bucket["stockout_events"] += outcome["stockout_events"]
            bucket["served_units"] += outcome["served_units"]
            bucket["demand_units"] += outcome["demand_units"]
            bucket["ending_inventory"] += outcome["ending_inventory"]
            bucket["average_inventory_sum"] += outcome["average_inventory"]
            bucket["holding_cost"] += outcome["holding_cost"]
            bucket["stockout_cost"] += outcome["stockout_cost"]
            bucket["sku_days"] += len(demand)
            bucket["replenishment_orders"] += order_flags[name]
            bucket["purchase_cost"] += quantities[name] * float(record.unit_cost)
            if order_flags[name]:
                bucket["ordering_cost"] += float(record.ordering_cost)
    results = []
    for name, bucket in summaries.items():
        demand_units = bucket["demand_units"]
        bucket["service_level"] = 1.0 if demand_units == 0 else bucket["served_units"] / demand_units
        bucket["average_inventory"] = 0.0 if bucket["sku_days"] == 0 else bucket["average_inventory_sum"] / max(bucket["sku_days"] / horizon, 1)
        bucket["excess_inventory"] = bucket["ending_inventory"]
        bucket["total_operational_cost"] = bucket["holding_cost"] + bucket["stockout_cost"] + bucket["ordering_cost"]
        bucket.pop("average_inventory_sum")
        bucket.pop("sku_days")
        results.append(bucket)
    return results


def simulate_inventory(
    opening_stock: float,
    demand: np.ndarray,
    arrivals: np.ndarray,
    holding_cost_per_day: float,
    stockout_penalty: float,
) -> dict[str, float]:
    """Replay one SKU over the forecast horizon."""
    stock = max(float(opening_stock), 0.0)
    served = 0.0
    demand_total = 0.0
    stockouts = 0
    holding = 0.0
    inventory_sum = 0.0
    for day, day_demand in enumerate(np.asarray(demand, dtype=float)):
        day_demand = max(float(day_demand), 0.0)
        stock += max(float(arrivals[day]), 0.0)
        demand_total += day_demand
        if stock + 1e-9 < day_demand:
            served += stock
            stock = 0.0
            if day_demand > 0:
                stockouts += 1
        else:
            stock -= day_demand
            served += day_demand
        inventory_sum += stock
        holding += stock * holding_cost_per_day
    days = max(len(demand), 1)
    return {
        "stockout_events": stockouts,
        "served_units": served,
        "demand_units": demand_total,
        "ending_inventory": stock,
        "average_inventory": inventory_sum / days,
        "holding_cost": holding,
        "stockout_cost": (demand_total - served) * stockout_penalty,
    }


def _recommendation_table(position: pd.DataFrame, solution: dict[str, Any], settings: Settings) -> pd.DataFrame:
    chosen = {
        (order["product_id"], order["warehouse_id"]): order
        for order in solution["orders"]
    }
    rows = []
    for index, record in enumerate(position.itertuples(index=False), start=1):
        order = chosen.get((record.product_id, record.warehouse_id), {})
        quantity = float(order.get("order_quantity", 0.0))
        rows.append(
            {
                "recommendation_id": f"REC-{index:06d}",
                "product_id": record.product_id,
                "product_name": record.product_name,
                "category": record.category,
                "warehouse_id": record.warehouse_id,
                "warehouse_name": record.warehouse_name,
                "store_id": record.store_id,
                "supplier_id": record.supplier_id,
                "supplier_name": record.supplier_name,
                "recommended_quantity": quantity,
                "reorder_point_quantity": float(record.reorder_quantity),
                "reorder_point": float(record.reorder_point),
                "calculated_safety_stock": float(record.calculated_safety_stock),
                "estimated_purchase_cost": quantity * float(record.unit_cost),
                "estimated_cost": float(order.get("operational_cost_total", 0.0)) + quantity * float(record.unit_cost),
                "recommendation_date": record.as_of_date,
                "risk_level": record.risk_level,
                "method": solution["method"],
                "optimal": bool(solution["optimal"]),
                "method_note": solution.get("note")
                or (
                    "Google OR-Tools CP-SAT minimised ordering, holding and stockout cost."
                    if solution["method"] == "ortools_cp_sat"
                    else "Greedy heuristic. This is not a proven optimum."
                ),
                "unit_cost": float(record.unit_cost),
                "minimum_order_quantity": int(record.minimum_order_quantity),
                "currency": settings.currency,
                "model_version": record.model_version,
                "as_of_date": record.as_of_date,
            }
        )
    return pd.DataFrame(rows)


def _open_arrivals(
    purchase_orders: pd.DataFrame,
    product_id: str,
    warehouse_id: str,
    dates: list[pd.Timestamp],
) -> np.ndarray:
    arrivals = np.zeros(len(dates))
    if purchase_orders.empty:
        return arrivals
    subset = purchase_orders.loc[
        (purchase_orders["product_id"] == product_id)
        & (purchase_orders["warehouse_id"] == warehouse_id)
        & (purchase_orders["order_status"].astype(str) == "OPEN")
    ]
    if subset.empty:
        return arrivals
    date_index = {pd.Timestamp(day).normalize(): index for index, day in enumerate(dates)}
    for record in subset.itertuples(index=False):
        index = date_index.get(pd.Timestamp(record.expected_delivery_date).normalize())
        if index is not None:
            arrivals[index] += float(record.order_quantity)
    return arrivals


def _with_new_order(arrivals: np.ndarray, dates: list[pd.Timestamp], quantity: int, lead_time_days: int) -> np.ndarray:
    updated = arrivals.copy()
    if quantity > 0 and dates and lead_time_days < len(dates):
        updated[max(lead_time_days, 0)] += quantity
    return updated


def _empty_summary(name: str) -> dict[str, Any]:
    return {
        "policy": name,
        "stockout_events": 0,
        "served_units": 0.0,
        "demand_units": 0.0,
        "ending_inventory": 0.0,
        "average_inventory_sum": 0.0,
        "holding_cost": 0.0,
        "stockout_cost": 0.0,
        "ordering_cost": 0.0,
        "purchase_cost": 0.0,
        "replenishment_orders": 0,
        "sku_days": 0,
        "data_note": "Simulated on the forecast path. Supplier and stock inputs are synthetic in sample mode.",
    }
