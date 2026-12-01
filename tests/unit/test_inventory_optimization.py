"""Inventory formulas and replenishment constraints."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src.inventory.replenishment import order_up_to_quantity
from src.inventory.safety_stock import expected_lead_time_demand, reorder_point, safety_stock
from src.inventory.stockout_risk import classify_risk, project_coverage
from src.optimization.optimizer import heuristic_replenishment, optimize_replenishment
from src.optimization.scenarios import simulate_inventory


def test_safety_stock_and_reorder_point():
    assert safety_stock(2, 4, 1.65) == pytest.approx(1.65 * 2 * math.sqrt(4))
    assert reorder_point(40, 6.6) == pytest.approx(46.6)
    assert expected_lead_time_demand(np.array([2, 2, 2, 4]), 2) == 4


def test_risk_categories():
    assert classify_risk(2, 10, 7, 0.95, 5, 10) == "CRITICAL"
    assert classify_risk(8, 10, 7, 0.95, 20, 2) == "HIGH"
    assert classify_risk(12, 10, 7, 0.95, 40, 2) == "MEDIUM"
    assert classify_risk(40, 10, 7, 0.95, 80, 2) == "LOW"
    assert classify_risk(40, 10, 7, 0.70, 80, 2) == "MEDIUM"
    coverage = project_coverage(5, np.array([10, 10]), [pd.Timestamp("2025-01-01"), pd.Timestamp("2025-01-02")])
    assert coverage["cover_days"] == pytest.approx(0.5)
    assert coverage["stockout_date"] == pd.Timestamp("2025-01-01")


def test_reorder_quantity_respects_position_and_moq():
    assert order_up_to_quantity(100, 40, 20, 10, 5, 6) == 0
    assert order_up_to_quantity(10, 40, 20, 10, 5, 6) == pytest.approx(25)


def test_optimizer_respects_budget_capacity_and_moq():
    lines = pd.DataFrame(
        [
            _line("A", "W1", "S1", unit_cost=1, demand=10, penalty=100),
            _line("B", "W1", "S1", unit_cost=1, demand=10, penalty=100),
        ]
    )
    result = optimize_replenishment(lines, budget=10, warehouse_capacity={"W1": 100}, supplier_capacity={"S1": 100}, time_limit_seconds=5)
    quantities = [order["order_quantity"] for order in result["orders"]]
    assert sum(quantities) <= 10
    assert result["total_purchase_cost"] <= 10 + 1e-6
    assert all(quantity == 0 or quantity >= 1 for quantity in quantities)
    assert result["method"] in {"ortools_cp_sat", "heuristic_fallback"}
    do_nothing = 20 * 100
    assert result["total_operational_cost"] < do_nothing


def test_heuristic_is_labeled_and_not_called_optimal():
    line = _prepare_for_heuristic()
    result = heuristic_replenishment([line], budget=100, warehouse_capacity={"W1": 10}, supplier_capacity={"S1": 10})
    assert result["method"] == "heuristic_fallback"
    assert result["optimal"] is False
    assert result["orders"][0]["order_quantity"] <= 10


def test_simulation_records_a_stockout():
    outcome = simulate_inventory(5, np.array([3, 4]), np.array([0, 0]), holding_cost_per_day=0.1, stockout_penalty=2)
    assert outcome["stockout_events"] == 1
    assert outcome["served_units"] == pytest.approx(5)
    assert outcome["demand_units"] == pytest.approx(7)


def _line(product, warehouse, supplier, unit_cost, demand, penalty):
    return {
        "product_id": product,
        "warehouse_id": warehouse,
        "supplier_id": supplier,
        "available_stock": 0,
        "pipeline_stock": 0,
        "current_stock": 0,
        "horizon_demand": demand,
        "demand_during_lead_time": 0,
        "calculated_safety_stock": 0,
        "unit_cost": unit_cost,
        "storage_cost_per_unit": 0,
        "stockout_penalty": penalty,
        "ordering_cost": 0,
        "minimum_order_quantity": 1,
        "minimum_order_value": 0,
        "horizon_days": 7,
        "active_status": True,
        "warehouse_capacity": 100,
        "supplier_capacity": 100,
    }


def _prepare_for_heuristic():
    from src.optimization.optimizer import _prepare_line

    return _prepare_line(_line("A", "W1", "S1", unit_cost=2, demand=20, penalty=5))
