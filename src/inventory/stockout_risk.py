"""Stock projection and stockout risk categories.

Risk uses the forecast path, on-hand stock, open purchase-order arrivals and the
supplier lead time. It is not a stored label from the synthetic data.

Categories, evaluated in order:

- CRITICAL: available stock is already zero while demand is positive, or projected
  cover is at most half the supplier lead time.
- HIGH: projected cover is at most the supplier lead time.
- MEDIUM: projected cover is at most lead time plus the review period.
- LOW: projected cover exceeds lead time plus the review period.

If the supplier reliability score is below 0.75, the category is escalated by
one level. LOW becomes MEDIUM, MEDIUM becomes HIGH, and HIGH becomes CRITICAL.

Overstock is a separate flag: cover above 90 days and available stock above
1.5 times the reorder point. A product can be LOW risk and still be overstocked.
"""

from __future__ import annotations

import math
from datetime import timedelta
from typing import Any

import numpy as np
import pandas as pd

RISK_RANK = {"LOW": 0, "MEDIUM": 1, "HIGH": 2, "CRITICAL": 3}
ESCALATION = {"LOW": "MEDIUM", "MEDIUM": "HIGH", "HIGH": "CRITICAL", "CRITICAL": "CRITICAL"}


def project_coverage(
    available_stock: float,
    daily_forecast: np.ndarray,
    forecast_dates: list[pd.Timestamp],
    arrivals_by_day: np.ndarray | None = None,
    average_daily_demand: float = 0.0,
) -> dict[str, Any]:
    """Walk the forecast and return cover days plus the first stockout date."""
    forecast = np.asarray(daily_forecast, dtype=float)
    arrivals = np.zeros(len(forecast)) if arrivals_by_day is None else np.asarray(arrivals_by_day, dtype=float)
    if len(arrivals) != len(forecast):
        raise ValueError("arrivals_by_day must have one value per forecast day")
    stock = max(float(available_stock), 0.0)
    for index, demand in enumerate(forecast):
        demand = max(float(demand), 0.0)
        stock += max(float(arrivals[index]), 0.0)
        if demand > stock:
            fraction = stock / demand if demand else 0.0
            cover = index + fraction
            stockout_date = pd.Timestamp(forecast_dates[index]) if forecast_dates else None
            return {"cover_days": float(cover), "stockout_date": stockout_date, "ending_stock": 0.0}
        stock -= demand
    if average_daily_demand <= 1e-9:
        return {"cover_days": math.inf, "stockout_date": None, "ending_stock": stock}
    extra_days = stock / average_daily_demand
    cover = len(forecast) + extra_days
    stockout_date = None
    if forecast_dates and cover <= 365:
        stockout_date = pd.Timestamp(forecast_dates[0]) + timedelta(days=int(math.floor(cover)))
    return {"cover_days": float(cover), "stockout_date": stockout_date, "ending_stock": float(stock)}


def classify_risk(
    cover_days: float,
    lead_time_days: float,
    review_period_days: int,
    reliability_score: float,
    available_stock: float,
    average_daily_demand: float,
) -> str:
    """Classify stockout risk from cover, lead time and supplier reliability."""
    if available_stock <= 0 and average_daily_demand > 0:
        level = "CRITICAL"
    elif cover_days <= 0.5 * max(lead_time_days, 0):
        level = "CRITICAL"
    elif cover_days <= lead_time_days:
        level = "HIGH"
    elif cover_days <= lead_time_days + review_period_days:
        level = "MEDIUM"
    else:
        level = "LOW"
    if reliability_score < 0.75:
        level = ESCALATION[level]
    return level


def is_overstock(cover_days: float, available_stock: float, reorder_point_units: float) -> bool:
    return bool(cover_days > 90 and available_stock > 1.5 * max(reorder_point_units, 0.0))
