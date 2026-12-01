"""Base reorder-point recommendations.

These quantities are a transparent order-up-to policy. They are not the output of
the cost minimiser. The optimisation module may replace the recommended quantity
and records which method produced it.
"""

from __future__ import annotations

import math

import numpy as np


def order_up_to_quantity(
    inventory_position: float,
    reorder_point_units: float,
    lead_time_demand: float,
    review_period_demand: float,
    safety_stock_units: float,
    minimum_order_quantity: int,
) -> float:
    """Order enough to reach lead-time demand, review demand and safety stock.

    No order is created while the inventory position is above the reorder point.
    A positive order is raised to the minimum order quantity.
    """
    if inventory_position > reorder_point_units:
        return 0.0
    target = lead_time_demand + review_period_demand + safety_stock_units
    quantity = max(0.0, target - inventory_position)
    if quantity <= 0:
        return 0.0
    moq = max(int(minimum_order_quantity), 1)
    if quantity < moq:
        return float(moq)
    return float(math.ceil(quantity))


def review_period_demand(daily_forecast: np.ndarray, review_period_days: int) -> float:
    forecast = np.asarray(daily_forecast, dtype=float)
    forecast = forecast[np.isfinite(forecast)]
    if review_period_days <= 0 or len(forecast) == 0:
        return 0.0
    return float(np.mean(forecast) * review_period_days)
