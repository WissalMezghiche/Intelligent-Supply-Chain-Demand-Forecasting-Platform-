"""Feature engineering correctness and leakage tests."""

from __future__ import annotations

import pandas as pd
import pytest

from src.features.time_series_features import add_time_series_features
from src.forecasting.training import time_split


def _panel(sales: list[float], price: float = 10.0) -> pd.DataFrame:
    dates = pd.date_range("2024-01-01", periods=len(sales), freq="D")
    return pd.DataFrame(
        {
            "item_id": "A",
            "store_id": "S1",
            "dept_id": "FOODS_1",
            "cat_id": "FOODS",
            "date": dates,
            "sales": sales,
            "sell_price": price,
            "event_name": None,
        }
    )


def test_lag_and_rolling_match_known_series():
    features = add_time_series_features(_panel(list(range(1, 31))))
    last = features.iloc[-1]
    assert last["lag_1"] == 29
    assert last["lag_7"] == 23
    assert last["lag_14"] == 16
    assert last["lag_28"] == 2
    assert last["rolling_mean_7"] == 26
    assert last["rolling_mean_28"] == pytest.approx(15.5)
    assert last["historical_average_demand"] == pytest.approx(15)


def test_shuffled_rows_produce_the_same_features():
    frame = _panel(list(range(1, 40)))
    shuffled = frame.sample(frac=1, random_state=7)
    left = add_time_series_features(frame).sort_values("date").reset_index(drop=True)
    right = add_time_series_features(shuffled).sort_values("date").reset_index(drop=True)
    pd.testing.assert_series_equal(left["lag_7"], right["lag_7"], check_names=False)
    pd.testing.assert_series_equal(left["rolling_mean_14"], right["rolling_mean_14"], check_names=False)


def test_future_sales_and_prices_do_not_change_past_features():
    frame = _panel(list(range(1, 50)))
    altered = frame.copy()
    cutoff = frame["date"].iloc[30]
    altered.loc[altered["date"] > cutoff, "sales"] = 100000
    altered.loc[altered["date"] > cutoff, "sell_price"] = 999
    left = add_time_series_features(frame)
    right = add_time_series_features(altered)
    columns = [
        column
        for column in left.columns
        if column.startswith(("lag_", "rolling_"))
        or column in {"recent_demand_growth", "demand_volatility", "historical_average_demand", "price_change"}
    ]
    past = left["date"] <= cutoff
    pd.testing.assert_frame_equal(
        left.loc[past, columns].reset_index(drop=True),
        right.loc[past, columns].reset_index(drop=True),
    )


def test_time_split_keeps_dates_in_order():
    split = time_split(_panel(list(range(90))), horizon=14)
    assert split["train"]["date"].max() < split["validation"]["date"].min()
    assert split["validation"]["date"].max() < split["test"]["date"].min()
    assert (split["test"]["date"].max() - split["test"]["date"].min()).days == 13
