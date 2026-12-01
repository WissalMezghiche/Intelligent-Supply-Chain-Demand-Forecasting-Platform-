"""Recursive multi-step demand forecasts.

The model is trained to predict the next day. For a 28-day forecast the prediction
for day t is appended to the history before the features for day t+1 are built.
Actual sales on or after the origin are never copied into that history.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.features.time_series_features import add_time_series_features
from src.forecasting.boosting import DemandForecaster
from src.ingestion.synthetic_generator import EVENTS

PANEL_COLUMNS = ["item_id", "store_id", "dept_id", "cat_id", "date", "sales", "sell_price", "event_name"]
EVENT_BY_MONTH_DAY = {key: name for key, name, _kind, _boost in EVENTS}


def recursive_forecast(
    model: DemandForecaster,
    history: pd.DataFrame,
    future: pd.DataFrame,
) -> pd.DataFrame:
    """Forecast every row in `future` one day at a time.

    `future` supplies known covariates (date, price, event, product and store).
    Its sales column is ignored.
    """
    if future.empty:
        return pd.DataFrame()
    working = _panel(history)
    future_panel = _panel(future)
    future_panel["date"] = pd.to_datetime(future_panel["date"]).dt.normalize()
    outputs: list[pd.DataFrame] = []
    for step, day in enumerate(sorted(future_panel["date"].unique())):
        skeleton = future_panel.loc[future_panel["date"] == day, PANEL_COLUMNS].copy()
        skeleton["sales"] = np.nan
        combined = pd.concat([working, skeleton], ignore_index=True)
        features = add_time_series_features(combined)
        today = features.loc[pd.to_datetime(features["date"]).dt.normalize() == day].copy()
        if today.empty:
            continue
        predicted = model.predict(today)
        sigma = float(model.residual_std) * np.sqrt(step + 1)
        today["predicted_demand"] = predicted
        today["lower_confidence_bound"] = np.maximum(0.0, predicted - 1.96 * sigma)
        today["upper_confidence_bound"] = predicted + 1.96 * sigma
        today["horizon_day"] = step + 1
        today["model_name"] = model.backend
        today["model_version"] = model.model_version
        outputs.append(today)
        lookup = today.set_index(["item_id", "store_id"])["predicted_demand"]
        skeleton["sales"] = [
            float(lookup.loc[(item_id, store_id)])
            for item_id, store_id in zip(skeleton["item_id"], skeleton["store_id"], strict=True)
        ]
        working = pd.concat([working, skeleton[PANEL_COLUMNS]], ignore_index=True)
    if not outputs:
        return pd.DataFrame()
    return pd.concat(outputs, ignore_index=True)


def build_forward_covariates(history: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Create future covariate rows after the last observed date.

    Price is carried forward from the last observed price. Event names come from
    the platform's fixed retail calendar, which is an assumption for dates that
    are not in the historical calendar extract.
    """
    panel = _panel(history)
    latest = panel.sort_values("date").groupby(["item_id", "store_id"], as_index=False).tail(1)
    last_date = pd.Timestamp(panel["date"].max()).normalize()
    frames = []
    for step in range(1, horizon + 1):
        day = last_date + pd.Timedelta(days=step)
        chunk = latest.copy()
        chunk["date"] = day
        chunk["sales"] = np.nan
        chunk["event_name"] = EVENT_BY_MONTH_DAY.get(day.strftime("%m-%d"))
        frames.append(chunk[PANEL_COLUMNS])
    return pd.concat(frames, ignore_index=True)


def prediction_frame(details: pd.DataFrame, actual: pd.DataFrame | None = None) -> pd.DataFrame:
    """Reduce a recursive forecast to the columns stored in Gold."""
    frame = details.copy()
    frame["product_id"] = frame["item_id"]
    columns = [
        "product_id",
        "item_id",
        "store_id",
        "date",
        "predicted_demand",
        "lower_confidence_bound",
        "upper_confidence_bound",
        "horizon_day",
        "model_name",
        "model_version",
    ]
    result = frame[columns].rename(columns={"date": "forecast_date"})
    if actual is not None and not actual.empty:
        actuals = actual[["item_id", "store_id", "date", "sales"]].rename(
            columns={"date": "forecast_date", "sales": "actual"}
        )
        actuals["forecast_date"] = pd.to_datetime(actuals["forecast_date"]).dt.normalize()
        result["forecast_date"] = pd.to_datetime(result["forecast_date"]).dt.normalize()
        result = result.merge(actuals, on=["item_id", "store_id", "forecast_date"], how="left")
    else:
        result["actual"] = np.nan
    return result


def _panel(frame: pd.DataFrame) -> pd.DataFrame:
    working = frame.copy()
    if "dept_id" not in working.columns and "department" in working.columns:
        working["dept_id"] = working["department"]
    if "cat_id" not in working.columns and "category" in working.columns:
        working["cat_id"] = working["category"]
    for column in PANEL_COLUMNS:
        if column not in working.columns:
            working[column] = np.nan if column in {"sales", "sell_price"} else None
    working["date"] = pd.to_datetime(working["date"]).dt.normalize()
    return working[PANEL_COLUMNS]


def attach_forecast_ids(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    result.insert(0, "forecast_id", [f"FC-{index:07d}" for index in range(1, len(result) + 1)])
    return result


def summarise_prediction_run(frame: pd.DataFrame) -> dict[str, Any]:
    if frame.empty:
        return {"rows": 0}
    return {
        "rows": int(len(frame)),
        "series": int(frame.groupby(["product_id", "store_id"]).ngroups),
        "start_date": str(pd.Timestamp(frame["forecast_date"].min()).date()),
        "end_date": str(pd.Timestamp(frame["forecast_date"].max()).date()),
        "model_name": str(frame["model_name"].iloc[0]),
        "model_version": str(frame["model_version"].iloc[0]),
    }
