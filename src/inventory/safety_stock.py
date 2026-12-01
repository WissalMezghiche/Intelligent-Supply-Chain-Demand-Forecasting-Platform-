"""Safety stock and reorder point.

The initial policy uses a constant-lead-time statistical safety stock:

    safety_stock = Z * sigma_demand * sqrt(lead_time_days)

sigma_demand is the sample standard deviation of daily demand.
lead_time_days is the supplier's average lead time and is treated as constant.
Z is the normal service-level factor (the default 1.65 is about a 95% cycle service level).

Assumptions and limitations:
- Daily demand is treated as independent from day to day.
- Lead time does not vary inside the formula. Supplier delay is handled separately
  by the stockout-risk escalation rule.
- The normal approximation is weak for intermittent hobby items.
- This is not a guaranteed service level once lead time, forecast error and
  supply constraints interact.

Reorder point:

    reorder_point = expected_demand_during_lead_time + safety_stock

Expected lead-time demand is the sum of the daily forecast over the lead time
when a forecast exists. It is not mixed with a different time unit.
"""

from __future__ import annotations

import math

import numpy as np


def safety_stock(demand_std: float, lead_time_days: float, service_level_z: float) -> float:
    """Return safety stock in the same unit as daily demand."""
    if demand_std < 0:
        raise ValueError("demand_std must be non-negative")
    if lead_time_days < 0:
        raise ValueError("lead_time_days must be non-negative")
    if service_level_z < 0:
        raise ValueError("service_level_z must be non-negative")
    return float(service_level_z * demand_std * math.sqrt(lead_time_days))


def expected_lead_time_demand(daily_forecast: np.ndarray, lead_time_days: float) -> float:
    """Sum forecast demand over the lead time, in demand units."""
    if lead_time_days <= 0:
        return 0.0
    forecast = np.asarray(daily_forecast, dtype=float)
    forecast = forecast[np.isfinite(forecast)]
    whole_days = int(math.floor(lead_time_days))
    fraction = lead_time_days - whole_days
    if len(forecast) == 0:
        return 0.0
    if len(forecast) >= whole_days:
        total = float(np.sum(forecast[:whole_days]))
        if fraction > 0 and len(forecast) > whole_days:
            total += fraction * float(forecast[whole_days])
        elif fraction > 0:
            total += fraction * float(np.mean(forecast))
        return total
    return float(np.mean(forecast) * lead_time_days)


def reorder_point(expected_lead_time_demand_units: float, safety_stock_units: float) -> float:
    """Return the inventory position that should trigger replenishment."""
    if expected_lead_time_demand_units < 0 or safety_stock_units < 0:
        raise ValueError("Reorder-point inputs must be non-negative")
    return float(expected_lead_time_demand_units + safety_stock_units)
