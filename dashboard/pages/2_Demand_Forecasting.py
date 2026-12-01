"""Historical demand, holdout backtest and the forward 28-day forecast."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import plotly.express as px
import streamlit as st

from src.common.exceptions import DataNotAvailableError
from dashboard.common import SERIES_COLORS, demand_figure, get_context, guard, page_header, section, show_chart, show_table
from dashboard.theme import apply_theme

apply_theme()
settings, data = get_context()
page_header(
    "Demand forecasting",
    "One series at a time. The forward window is the next 28 days and does not use future actuals.",
)
forecasts = guard(lambda: data.forecasts(limit=100_000))
products = sorted(forecasts["product_id"].astype(str).unique())
stores = sorted(forecasts["store_id"].astype(str).unique())
try:
    metrics = data.model_metrics()
    models = ["selected", *list(metrics.get("models", {}))]
except DataNotAvailableError:
    metrics = None
    models = ["selected"]

with st.container(border=True):
    left, middle, right = st.columns(3)
    product_id = left.selectbox("Product", products)
    store_id = middle.selectbox("Store", stores)
    model_name = right.selectbox("Backtest model", models)

history = guard(lambda: data.product_history(product_id, store_id)).tail(90)
future = forecasts.loc[(forecasts["product_id"] == product_id) & (forecasts["store_id"] == store_id)].copy()
window = "n/a"
model_version = "n/a"
if not future.empty:
    window = f"{str(future['forecast_date'].min())[:10]} to {str(future['forecast_date'].max())[:10]}"
    model_version = str(future["model_version"].iloc[0])
st.caption(f"Forward window {window} · model {model_version}")

history_chart = history[["date", "sales"]].rename(columns={"sales": "units"})
future_chart = future[["forecast_date", "predicted_demand", "lower_confidence_bound", "upper_confidence_bound"]].rename(
    columns={"forecast_date": "date", "predicted_demand": "units"}
)
show_chart(demand_figure(history_chart, future_chart), height=420)
st.caption("The shaded band uses the one-step validation residual scaled by the square root of the horizon day. It is approximate.")

if metrics:
    rows = [{"model": name, **values} for name, values in metrics["models"].items() if isinstance(values, dict)]
    section("Holdout comparison")
    show_table(pd.DataFrame(rows), height=280)
    st.caption(metrics["notes"][0] if metrics.get("notes") else "Offline holdout.")

try:
    chosen = None if model_name == "selected" else model_name
    if model_name == "selected" and metrics:
        chosen = metrics.get("selected_model")
    backtest = data.backtest(product_id=product_id, store_id=store_id, model_name=chosen)
    if not backtest.empty:
        long = backtest.melt(id_vars=["date"], value_vars=["actual", "predicted"], var_name="series", value_name="units")
        comparison = px.line(
            long,
            x="date",
            y="units",
            color="series",
            title=f"Holdout actual vs {chosen}",
            color_discrete_map=SERIES_COLORS,
        )
        show_chart(comparison)
except Exception as exc:
    st.info(f"Holdout chart is unavailable for this selection: {exc}")
