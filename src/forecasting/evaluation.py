"""Forecast accuracy metrics.

Definitions used by the platform
-------------------------------
MAE: average absolute error. Same units as demand.
RMSE: square root of average squared error. Penalises large misses more than MAE.
WAPE: sum of absolute errors divided by sum of absolute actual demand.
      A value of 0.25 means absolute error equal to 25% of total demand.
Bias: average of prediction minus actual. Positive bias means systematic over-forecast.
MASE: MAE divided by the mean absolute error of a seasonal naive forecast on the
      training history of the same series. Values below 1 beat that seasonal naive scale.
      The reported panel MASE is the unweighted mean of per-series MASE values.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true, y_pred = _pair(y_true, y_pred)
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true, y_pred = _pair(y_true, y_pred)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def wape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true, y_pred = _pair(y_true, y_pred)
    denominator = float(np.sum(np.abs(y_true)))
    if denominator == 0:
        return float("nan")
    return float(np.sum(np.abs(y_true - y_pred)) / denominator)


def forecast_bias(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true, y_pred = _pair(y_true, y_pred)
    return float(np.mean(y_pred - y_true))


def mase(y_true: np.ndarray, y_pred: np.ndarray, y_train: np.ndarray, seasonality: int = 7) -> float:
    """Scale MAE by the in-sample seasonal naive error of one series."""
    scale = seasonal_naive_scale(y_train, seasonality)
    if scale is None or scale == 0 or np.isnan(scale):
        return float("nan")
    return float(mae(y_true, y_pred) / scale)


def seasonal_naive_scale(y_train: np.ndarray, seasonality: int = 7) -> float | None:
    history = np.asarray(y_train, dtype=float)
    history = history[~np.isnan(history)]
    if len(history) <= seasonality:
        return None
    return float(np.mean(np.abs(history[seasonality:] - history[:-seasonality])))


def panel_metrics(predictions: pd.DataFrame, train_panel: pd.DataFrame, seasonality: int = 7) -> dict[str, float]:
    """Compute pooled error metrics and the mean per-series MASE."""
    if predictions.empty:
        return {"mae": float("nan"), "rmse": float("nan"), "wape": float("nan"), "mase": float("nan"), "bias": float("nan")}
    actual = predictions["actual"].to_numpy(dtype=float)
    predicted = predictions["predicted"].to_numpy(dtype=float)
    scores: list[float] = []
    train_groups = {key: group.sort_values("date") for key, group in train_panel.groupby(["item_id", "store_id"], sort=False)}
    for key, group in predictions.groupby(["item_id", "store_id"], sort=False):
        history = train_groups.get(key)
        if history is None:
            continue
        scores.append(
            mase(
                group["actual"].to_numpy(dtype=float),
                group["predicted"].to_numpy(dtype=float),
                history["sales"].to_numpy(dtype=float),
                seasonality,
            )
        )
    return {
        "mae": mae(actual, predicted),
        "rmse": rmse(actual, predicted),
        "wape": wape(actual, predicted),
        "mase": float(np.nanmean(scores)) if scores else float("nan"),
        "bias": forecast_bias(actual, predicted),
        "n_predictions": int(len(predictions)),
        "n_series": int(predictions.groupby(["item_id", "store_id"]).ngroups),
    }


def _pair(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    actual = np.asarray(y_true, dtype=float)
    predicted = np.asarray(y_pred, dtype=float)
    if actual.shape != predicted.shape:
        raise ValueError("Actual and predicted arrays must have the same shape")
    mask = ~np.isnan(actual) & ~np.isnan(predicted)
    if not mask.any():
        raise ValueError("No finite actual/predicted pairs were supplied")
    return actual[mask], predicted[mask]
