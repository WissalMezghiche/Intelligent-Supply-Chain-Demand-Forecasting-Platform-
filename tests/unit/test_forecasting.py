"""Baselines, metrics and a tiny LightGBM fit."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.forecasting.baselines import moving_average_forecast, naive_forecast, seasonal_naive_forecast
from src.forecasting.boosting import DemandForecaster, trainable_rows
from src.forecasting.evaluation import forecast_bias, mae, mase, rmse, wape
from src.forecasting.lightgbm_model import train_lightgbm
from src.forecasting.prediction import recursive_forecast
from src.features.time_series_features import add_time_series_features
from src.forecasting.training import time_split
from tests.conftest import isolated_settings


def test_baseline_values():
    history = np.array([1, 2, 3, 4, 5, 6, 7, 8], dtype=float)
    assert np.all(naive_forecast(history, 3) == 8)
    assert np.all(seasonal_naive_forecast(history, 2, seasonality=7) == np.array([2, 3]))
    assert moving_average_forecast(history, 2, window=7) == pytest.approx([np.mean(history[-7:])] * 2)


def test_error_metrics():
    actual = np.array([10.0, 10.0])
    predicted = np.array([8.0, 12.0])
    assert mae(actual, predicted) == 2
    assert rmse(actual, predicted) == 2
    assert wape(actual, predicted) == pytest.approx(0.2)
    assert forecast_bias(actual, predicted) == 0
    history = np.array([1, 3, 2, 5, 4, 6, 8, 2, 4, 3, 6, 5, 7, 9], dtype=float)
    scale = np.mean(np.abs(history[7:] - history[:-7]))
    assert mase(actual, predicted, history, seasonality=7) == pytest.approx(2 / scale)
    assert np.isnan(mase(actual, predicted, np.ones(20), seasonality=7))


def test_lightgbm_trains_and_ignores_future_actuals(tmp_path):
    rows = []
    for item in ("A", "B"):
        for day, value in enumerate(np.resize(np.array([4, 5, 6, 7, 8, 6, 3], dtype=float), 80)):
            rows.append(
                {
                    "item_id": item,
                    "store_id": "S1",
                    "dept_id": "FOODS_1",
                    "cat_id": "FOODS",
                    "date": pd.Timestamp("2024-01-01") + pd.Timedelta(days=day),
                    "sales": float(value),
                    "sell_price": 8.0,
                    "event_name": None,
                }
            )
    panel = pd.DataFrame(rows)
    features = add_time_series_features(panel)
    split = time_split(features, horizon=7)
    settings = isolated_settings(tmp_path)
    model = train_lightgbm(trainable_rows(split["train"]), trainable_rows(split["validation"]), settings, "lightgbm-test")
    origin = split["test_start"]
    history = panel.loc[panel["date"] < origin]
    future = panel.loc[panel["date"] >= origin].copy()
    first = recursive_forecast(model, history, future)
    corrupted = future.copy()
    corrupted["sales"] = 5000
    second = recursive_forecast(model, history, corrupted)
    pd.testing.assert_series_equal(
        first["predicted_demand"].reset_index(drop=True),
        second["predicted_demand"].reset_index(drop=True),
    )
    path = tmp_path / "model.joblib"
    model.save(str(path))
    loaded = DemandForecaster.load(str(path))
    assert loaded.backend == "lightgbm"
    assert len(loaded.predict(trainable_rows(split["validation"]).head(3))) == 3
