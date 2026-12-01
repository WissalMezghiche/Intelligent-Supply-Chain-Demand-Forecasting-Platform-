"""Inventory metrics derived from stock, history and the demand forecast."""

from __future__ import annotations

import numpy as np
import pandas as pd


def average_daily_demand(history: np.ndarray) -> float:
    values = np.asarray(history, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return 0.0
    return float(np.mean(values))


def demand_std(history: np.ndarray) -> float:
    values = np.asarray(history, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) < 2:
        return 0.0
    return float(np.std(values, ddof=1))


def inventory_turnover(average_daily: float, current_stock: float) -> float | None:
    """Annualised unit turnover. None when there is no stock to turn."""
    if current_stock <= 0:
        return None
    return float((average_daily * 365.0) / current_stock)


def days_of_inventory(available_stock: float, average_daily: float) -> float:
    if average_daily <= 1e-9:
        return float("inf") if available_stock > 0 else 0.0
    return float(max(available_stock, 0.0) / average_daily)


def historical_window(sales: pd.DataFrame, as_of: pd.Timestamp, days: int = 56) -> pd.DataFrame:
    start = pd.Timestamp(as_of) - pd.Timedelta(days=days - 1)
    return sales.loc[sales["date"] >= start].copy()
