"""Leakage-safe daily demand features.

Lag and rolling features at date t use sales from dates strictly before t.
Price on date t is treated as a known commercial input. Price change uses the
previous observed price, not a future price.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.common.exceptions import DataValidationError

LAGS = (1, 7, 14, 28)
ROLLING_MEAN_WINDOWS = (7, 14, 28)
ROLLING_STD_WINDOWS = (7, 28)
GROUP_COLUMNS = ["item_id", "store_id"]
NUMERIC_FEATURES = [
    "lag_1",
    "lag_7",
    "lag_14",
    "lag_28",
    "rolling_mean_7",
    "rolling_mean_14",
    "rolling_mean_28",
    "rolling_std_7",
    "rolling_std_28",
    "day_of_week",
    "day_of_month",
    "month",
    "quarter",
    "year",
    "week_of_year",
    "weekend_indicator",
    "sell_price",
    "price_change",
    "price_change_percentage",
    "recent_demand_growth",
    "demand_volatility",
    "historical_average_demand",
    "event_indicator",
]
CATEGORICAL_FEATURES = ["item_id", "store_id", "dept_id", "cat_id"]
MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def add_time_series_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of the panel with forecasting features appended."""
    required = {"item_id", "store_id", "date", "sales"}
    missing = required - set(frame.columns)
    if missing:
        raise DataValidationError(f"Feature input is missing columns: {sorted(missing)}")
    working = frame.copy()
    working["date"] = pd.to_datetime(working["date"])
    working["sales"] = pd.to_numeric(working["sales"], errors="coerce")
    if working["sales"].isna().all():
        raise DataValidationError("Feature input has no numeric sales values")
    if "sell_price" not in working.columns:
        working["sell_price"] = np.nan
    working["sell_price"] = pd.to_numeric(working["sell_price"], errors="coerce")
    for column, default in (("dept_id", "UNKNOWN"), ("cat_id", "UNKNOWN")):
        if column not in working.columns:
            working[column] = default
        working[column] = working[column].astype("string").fillna(default)
    working = working.sort_values(GROUP_COLUMNS + ["date"]).reset_index(drop=True)
    working["sell_price"] = working.groupby(GROUP_COLUMNS, sort=False)["sell_price"].ffill().bfill()

    sales = working["sales"].to_numpy(dtype=float)
    price = working["sell_price"].to_numpy(dtype=float)
    starts, ends = _group_bounds(working)
    columns = {f"lag_{lag}": np.full(len(working), np.nan) for lag in LAGS}
    for window in ROLLING_MEAN_WINDOWS:
        columns[f"rolling_mean_{window}"] = np.full(len(working), np.nan)
    for window in ROLLING_STD_WINDOWS:
        columns[f"rolling_std_{window}"] = np.full(len(working), np.nan)
    columns["historical_average_demand"] = np.full(len(working), np.nan)
    columns["price_change"] = np.full(len(working), np.nan)
    columns["price_change_percentage"] = np.full(len(working), np.nan)

    for start, end in zip(starts, ends, strict=True):
        series = sales[start:end]
        series_price = price[start:end]
        for lag in LAGS:
            columns[f"lag_{lag}"][start:end] = _shift(series, lag)
        for window in ROLLING_MEAN_WINDOWS:
            columns[f"rolling_mean_{window}"][start:end] = _past_rolling_mean(series, window)
        for window in ROLLING_STD_WINDOWS:
            columns[f"rolling_std_{window}"][start:end] = _past_rolling_std(series, window)
        columns["historical_average_demand"][start:end] = _past_expanding_mean(series)
        change = np.full(end - start, np.nan)
        percent = np.full(end - start, np.nan)
        if end - start > 1:
            change[1:] = series_price[1:] - series_price[:-1]
            previous = series_price[:-1]
            with np.errstate(divide="ignore", invalid="ignore"):
                percent[1:] = np.where(np.abs(previous) > 1e-9, change[1:] / previous, np.nan)
        columns["price_change"][start:end] = change
        columns["price_change_percentage"][start:end] = percent

    for name, values in columns.items():
        working[name] = values
    dates = working["date"]
    working["day_of_week"] = dates.dt.dayofweek.astype(int)
    working["day_of_month"] = dates.dt.day.astype(int)
    working["month"] = dates.dt.month.astype(int)
    working["quarter"] = dates.dt.quarter.astype(int)
    working["year"] = dates.dt.year.astype(int)
    working["week_of_year"] = dates.dt.isocalendar().week.astype(int)
    working["weekend_indicator"] = (dates.dt.dayofweek >= 5).astype(int)
    working["event_indicator"] = _event_indicator(working)
    mean_28 = working["rolling_mean_28"].to_numpy(dtype=float)
    mean_7 = working["rolling_mean_7"].to_numpy(dtype=float)
    std_28 = working["rolling_std_28"].to_numpy(dtype=float)
    growth = np.full(len(working), np.nan)
    volatility = np.full(len(working), np.nan)
    valid_growth = ~np.isnan(mean_28) & ~np.isnan(mean_7) & (np.abs(mean_28) > 1e-9)
    valid_volatility = ~np.isnan(mean_28) & ~np.isnan(std_28) & (np.abs(mean_28) > 1e-9)
    growth[valid_growth] = (mean_7[valid_growth] - mean_28[valid_growth]) / mean_28[valid_growth]
    volatility[valid_volatility] = std_28[valid_volatility] / np.abs(mean_28[valid_volatility])
    working["recent_demand_growth"] = growth
    working["demand_volatility"] = volatility
    return working


def _group_bounds(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    if frame.empty:
        return np.array([], dtype=int), np.array([], dtype=int)
    keys = frame["item_id"].astype(str) + "||" + frame["store_id"].astype(str)
    change = np.flatnonzero(keys.to_numpy()[1:] != keys.to_numpy()[:-1]) + 1
    starts = np.r_[0, change]
    ends = np.r_[change, len(frame)]
    return starts.astype(int), ends.astype(int)


def _shift(values: np.ndarray, lag: int) -> np.ndarray:
    out = np.full(len(values), np.nan)
    if len(values) > lag:
        out[lag:] = values[:-lag]
    return out


def _past_rolling_mean(values: np.ndarray, window: int) -> np.ndarray:
    """Mean of the previous `window` observations, excluding the current row."""
    n = len(values)
    out = np.full(n, np.nan)
    if n <= window:
        return out
    invalid = np.isnan(values)
    filled = np.where(invalid, 0.0, values)
    cumulative = np.cumsum(filled)
    counts = np.cumsum(~invalid)
    for index in range(window, n):
        total = cumulative[index - 1] - (cumulative[index - window - 1] if index - window - 1 >= 0 else 0.0)
        count = counts[index - 1] - (counts[index - window - 1] if index - window - 1 >= 0 else 0)
        if count == window:
            out[index] = total / window
    return out


def _past_rolling_std(values: np.ndarray, window: int) -> np.ndarray:
    """Sample standard deviation of the previous `window` observations."""
    n = len(values)
    out = np.full(n, np.nan)
    for index in range(window, n):
        chunk = values[index - window : index]
        if np.isnan(chunk).any():
            continue
        out[index] = float(np.std(chunk, ddof=1))
    return out


def _past_expanding_mean(values: np.ndarray) -> np.ndarray:
    n = len(values)
    out = np.full(n, np.nan)
    total = 0.0
    count = 0
    for index, value in enumerate(values):
        if count > 0:
            out[index] = total / count
        if not np.isnan(value):
            total += float(value)
            count += 1
    return out


def _event_indicator(frame: pd.DataFrame) -> np.ndarray:
    if "event_name" not in frame.columns:
        return np.zeros(len(frame), dtype=int)
    text = frame["event_name"].astype("string").str.strip().str.lower()
    active = text.notna() & ~text.isin(["", "none", "nan", "<na>", "null"])
    return active.astype(int).to_numpy()
