"""Reference forecasts used to judge the gradient-boosting models.

Multi-step baselines are produced from history that ends at the forecast origin.
They do not read actual demand on or after the origin.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def naive_forecast(history: np.ndarray, horizon: int) -> np.ndarray:
    """Repeat the last observed demand for every horizon day."""
    if len(history) == 0:
        raise ValueError("naive forecast requires at least one historical observation")
    return np.repeat(float(history[-1]), horizon)


def seasonal_naive_forecast(history: np.ndarray, horizon: int, seasonality: int = 7) -> np.ndarray:
    """Repeat the last seasonal cycle, using predicted values to extend the cycle."""
    if len(history) < seasonality:
        raise ValueError(f"seasonal naive forecast requires at least {seasonality} observations")
    extended = list(np.asarray(history, dtype=float))
    predictions = []
    for _ in range(horizon):
        value = extended[-seasonality]
        predictions.append(value)
        extended.append(value)
    return np.asarray(predictions, dtype=float)


def moving_average_forecast(history: np.ndarray, horizon: int, window: int = 7) -> np.ndarray:
    """Repeat the mean of the last observed window. The window is not updated with predictions."""
    if len(history) < window:
        raise ValueError(f"moving average forecast requires at least {window} observations")
    level = float(np.mean(np.asarray(history[-window:], dtype=float)))
    return np.repeat(level, horizon)


def baseline_predictions(panel: pd.DataFrame, origin: pd.Timestamp, horizon: int) -> pd.DataFrame:
    """Build naive, seasonal naive and moving-average predictions for every series."""
    origin = pd.Timestamp(origin)
    end = origin + pd.Timedelta(days=horizon)
    rows: list[dict] = []
    for (item_id, store_id), group in panel.groupby(["item_id", "store_id"], sort=False):
        ordered = group.sort_values("date")
        history = ordered.loc[ordered["date"] < origin, "sales"].to_numpy(dtype=float)
        actual = ordered.loc[(ordered["date"] >= origin) & (ordered["date"] < end)]
        if len(history) < 28 or actual.empty:
            continue
        forecasts = {
            "naive": naive_forecast(history, len(actual)),
            "seasonal_naive": seasonal_naive_forecast(history, len(actual), 7),
            "moving_average": moving_average_forecast(history, len(actual), 7),
        }
        for model_name, values in forecasts.items():
            for step, (_, row) in enumerate(actual.iterrows()):
                rows.append(
                    {
                        "item_id": item_id,
                        "store_id": store_id,
                        "date": row["date"],
                        "actual": float(row["sales"]),
                        "predicted": float(values[step]),
                        "model_name": model_name,
                        "horizon_day": step + 1,
                    }
                )
    return pd.DataFrame(rows)
