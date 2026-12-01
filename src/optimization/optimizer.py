"""Single-period replenishment optimisation.

The mathematical model minimises ordering, holding and stockout cost for one
replenishment cycle. Decision variables are the new order quantity of each
active product-warehouse line and whether that line is ordered.

Inventory balance inside the model:

    ending_position = stock_available_after_lead_time + order_quantity - coverable_demand

Demand during the supplier lead time that cannot be covered by stock already
on hand or by open purchase orders is treated as unavoidable. A new order is
not allowed to pretend it arrives immediately.

This is a single-period model, not a multi-echelon or multi-period schedule.
The scenario simulator applies the lead time on a daily clock and is the right
place to read service level. When OR-Tools is unavailable, the heuristic below
is used and is reported as a heuristic, not as an optimum.
"""

from __future__ import annotations

import math
from typing import Any

import pandas as pd

from src.common.exceptions import OptimizationError
from src.common.logging import get_logger

logger = get_logger(__name__)
COST_SCALE = 100
MAX_ORDER = 100000


def optimize_replenishment(
    lines: pd.DataFrame,
    budget: float,
    warehouse_capacity: dict[str, float],
    supplier_capacity: dict[str, float],
    time_limit_seconds: float,
) -> dict[str, Any]:
    """Solve the replenishment model, or return a labeled heuristic if needed."""
    if lines.empty:
        return {"method": "none", "optimal": False, "orders": [], "total_operational_cost": 0.0, "status": "EMPTY"}
    prepared = [_prepare_line(row) for row in lines.to_dict(orient="records")]
    try:
        import ortools  # noqa: F401
    except ImportError:
        logger.warning("OR-Tools is not installed. Using the greedy replenishment heuristic.")
        result = heuristic_replenishment(prepared, budget, warehouse_capacity, supplier_capacity)
        result["note"] = "OR-Tools is not installed. This result is a greedy heuristic, not a proven optimum."
        return result
    try:
        return _solve_cpsat(prepared, budget, warehouse_capacity, supplier_capacity, time_limit_seconds)
    except Exception as exc:
        logger.warning("OR-Tools solve failed (%s). Using the greedy heuristic.", exc)
        result = heuristic_replenishment(prepared, budget, warehouse_capacity, supplier_capacity)
        result["note"] = f"OR-Tools did not return a solution ({exc}). This result is a greedy heuristic, not a proven optimum."
        return result


def heuristic_replenishment(
    lines: list[dict[str, Any]],
    budget: float,
    warehouse_capacity: dict[str, float],
    supplier_capacity: dict[str, float],
) -> dict[str, Any]:
    """Greedy fill by stockout penalty. Not a mathematical optimum."""
    remaining_budget = float(budget)
    remaining_warehouse = {key: float(value) for key, value in warehouse_capacity.items()}
    remaining_supplier = {key: float(value) for key, value in supplier_capacity.items()}
    ranked = sorted(lines, key=lambda line: line["stockout_penalty"] * max(line["desired_quantity"], 1), reverse=True)
    orders = []
    for line in ranked:
        decision = dict(line)
        quantity = int(line["desired_quantity"])
        affordable = int(remaining_budget // line["unit_cost"]) if line["unit_cost"] > 0 else quantity
        quantity = min(
            quantity,
            affordable,
            int(remaining_warehouse.get(line["warehouse_id"], 0)),
            int(remaining_supplier.get(line["supplier_id"], 0)),
        )
        if quantity <= 0 or (line["minimum_order_quantity"] and quantity < line["minimum_order_quantity"]):
            quantity = 0
        if quantity > 0 and line["unit_cost"] * quantity < line["minimum_order_value"]:
            quantity = 0
        decision["order_quantity"] = quantity
        decision.update(_cost_terms(decision, quantity))
        if quantity > 0:
            remaining_budget -= line["unit_cost"] * quantity
            remaining_warehouse[line["warehouse_id"]] = remaining_warehouse.get(line["warehouse_id"], 0) - quantity
            remaining_supplier[line["supplier_id"]] = remaining_supplier.get(line["supplier_id"], 0) - quantity
        orders.append(decision)
    return _package(orders, "heuristic_fallback", optimal=False, status="HEURISTIC")


def _solve_cpsat(
    lines: list[dict[str, Any]],
    budget: float,
    warehouse_capacity: dict[str, float],
    supplier_capacity: dict[str, float],
    time_limit_seconds: float,
) -> dict[str, Any]:
    from ortools.sat.python import cp_model

    model = cp_model.CpModel()
    quantities = []
    order_flags = []
    holdings = []
    shortages = []
    for index, line in enumerate(lines):
        quantity = model.new_int_var(0, MAX_ORDER, f"q_{index}")
        flag = model.new_bool_var(f"y_{index}")
        holding = model.new_int_var(0, MAX_ORDER + abs(line["balance_base"]) + line["safety_stock"], f"h_{index}")
        shortage = model.new_int_var(0, max(line["coverable_demand"] + abs(line["balance_base"]), 1), f"s_{index}")
        if not line["active_status"]:
            model.add(quantity == 0)
        model.add(quantity >= int(line["minimum_order_quantity"])).only_enforce_if(flag)
        model.add(quantity == 0).only_enforce_if(flag.Not())
        minimum_value_units = 0
        if line["unit_cost"] > 0 and line["minimum_order_value"] > 0:
            minimum_value_units = int(math.ceil(line["minimum_order_value"] / line["unit_cost"]))
        if minimum_value_units > 0:
            model.add(quantity >= minimum_value_units).only_enforce_if(flag)
        model.add(holding - shortage == line["balance_base"] + quantity)
        quantities.append(quantity)
        order_flags.append(flag)
        holdings.append(holding)
        shortages.append(shortage)

    budget_cents = max(0, int(round(budget * COST_SCALE)))
    model.add(sum(int(round(line["unit_cost"] * COST_SCALE)) * quantity for line, quantity in zip(lines, quantities, strict=True)) <= budget_cents)
    for warehouse_id, capacity in warehouse_capacity.items():
        indexes = [index for index, line in enumerate(lines) if line["warehouse_id"] == warehouse_id]
        if indexes:
            model.add(sum(quantities[index] for index in indexes) <= max(0, int(math.floor(capacity))))
    for supplier_id, capacity in supplier_capacity.items():
        indexes = [index for index, line in enumerate(lines) if line["supplier_id"] == supplier_id]
        if indexes:
            model.add(sum(quantities[index] for index in indexes) <= max(0, int(math.floor(capacity))))

    objective = []
    for line, flag, holding, shortage in zip(lines, order_flags, holdings, shortages, strict=True):
        objective.append(int(round(line["ordering_cost"] * COST_SCALE)) * flag)
        objective.append(int(round(line["holding_cost_per_unit"] * COST_SCALE)) * holding)
        objective.append(int(round(line["stockout_penalty"] * COST_SCALE)) * shortage)
    model.minimize(sum(objective))
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = max(float(time_limit_seconds), 1.0)
    solver.parameters.num_search_workers = 4
    status = solver.solve(model)
    status_name = solver.StatusName(status)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        raise OptimizationError(f"OR-Tools status {status_name}")
    orders = []
    for line, quantity, holding, shortage in zip(lines, quantities, holdings, shortages, strict=True):
        decision = dict(line)
        chosen = int(solver.value(quantity))
        decision["order_quantity"] = chosen
        decision["holding_units"] = int(solver.value(holding))
        decision["shortage_units"] = int(solver.value(shortage)) + int(line["unavoidable_shortage"])
        decision.update(_cost_terms(decision, chosen))
        orders.append(decision)
    return _package(orders, "ortools_cp_sat", optimal=status == cp_model.OPTIMAL, status=status_name)


def _prepare_line(row: dict[str, Any]) -> dict[str, Any]:
    lead_demand = float(row.get("demand_during_lead_time", 0.0))
    horizon_demand = float(row.get("horizon_demand", lead_demand))
    available = float(row.get("available_stock", 0.0))
    pipeline = float(row.get("pipeline_stock", 0.0))
    coverable = max(0.0, horizon_demand - lead_demand)
    stock_after_lead = max(0.0, available + pipeline - lead_demand)
    unavoidable = max(0.0, lead_demand - available - pipeline)
    safety = max(0.0, float(row.get("calculated_safety_stock", 0.0)))
    base = int(round(stock_after_lead - coverable - safety))
    desired = max(0, int(math.ceil(max(0.0, coverable + safety - stock_after_lead))))
    moq = int(row.get("minimum_order_quantity") or 1)
    if 0 < desired < moq:
        desired = moq
    active = bool(row.get("active_status", True))
    if not active:
        desired = 0
    return {
        "product_id": row["product_id"],
        "warehouse_id": row["warehouse_id"],
        "supplier_id": row.get("supplier_id") or "UNASSIGNED",
        "unit_cost": max(float(row.get("unit_cost", 0.0)), 0.0),
        "holding_cost_per_unit": max(float(row.get("storage_cost_per_unit", 0.02)) * max(int(row.get("horizon_days", 28)), 1), 0.0),
        "stockout_penalty": max(float(row.get("stockout_penalty", 0.0)), 0.0),
        "ordering_cost": max(float(row.get("ordering_cost", 0.0)), 0.0),
        "minimum_order_quantity": moq,
        "minimum_order_value": max(float(row.get("minimum_order_value", 0.0)), 0.0),
        "coverable_demand": int(round(coverable)),
        "balance_base": base,
        "safety_stock": int(round(safety)),
        "unavoidable_shortage": int(round(unavoidable)),
        "desired_quantity": desired,
        "active_status": active,
    }


def _cost_terms(line: dict[str, Any], quantity: int) -> dict[str, float]:
    end_position = line["balance_base"] + quantity
    holding_units = max(end_position, 0)
    shortage_units = max(-end_position, 0) + line["unavoidable_shortage"]
    ordering = line["ordering_cost"] if quantity > 0 else 0.0
    holding = holding_units * line["holding_cost_per_unit"]
    stockout = shortage_units * line["stockout_penalty"]
    purchase = quantity * line["unit_cost"]
    return {
        "holding_units": holding_units,
        "shortage_units": shortage_units,
        "ordering_cost_total": ordering,
        "holding_cost_total": holding,
        "stockout_cost_total": stockout,
        "purchase_cost_total": purchase,
        "operational_cost_total": ordering + holding + stockout,
    }


def _package(orders: list[dict[str, Any]], method: str, optimal: bool, status: str) -> dict[str, Any]:
    operational = float(sum(order["operational_cost_total"] for order in orders))
    purchase = float(sum(order["purchase_cost_total"] for order in orders))
    return {
        "method": method,
        "optimal": optimal,
        "status": status,
        "orders": orders,
        "total_operational_cost": operational,
        "total_purchase_cost": purchase,
        "ordering_cost": float(sum(order["ordering_cost_total"] for order in orders)),
        "holding_cost": float(sum(order["holding_cost_total"] for order in orders)),
        "stockout_cost": float(sum(order["stockout_cost_total"] for order in orders)),
        "order_lines": int(sum(1 for order in orders if order["order_quantity"] > 0)),
    }
