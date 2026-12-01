"""Historical demand, holdout backtest and the forward 28-day forecast."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import plotly.express as px
import streamlit as st

from src.common.exceptions import DataNotAvailableError
from dashboard.common import PALETTE, get_context, guard
from dashboard.theme import apply_theme

apply_theme()
settings, data = get_context()
st.title("Demand forecasting")
forecasts = guard(lambda: data.forecasts(limit=100_000))
products = sorted(forecasts["product_id"].astype(str).unique())
stores = sorted(forecasts["store_id"].astype(str).unique())
try:
    metrics = data.model_metrics()
    models = ["selected", *list(metrics.get("models", {}))]
except DataNotAvailableError:
    metrics = None
    models = ["selected"]

left, middle, right = st.columns(3)
product_id = left.selectbox("Product", products)
store_id = middle.selectbox("Store", stores)
model_name = right.selectbox("Backtest model", models)

history = guard(lambda: data.product_history(product_id, store_id)).tail(90)
future = forecasts.loc[(forecasts["product_id"] == product_id) & (forecasts["store_id"] == store_id)].copy()
st.caption(
    f"Forward window {str(future['forecast_date'].min())[:10]} to {str(future['forecast_date'].max())[:10]} · "
    f"model {future['model_version'].iloc[0] if not future.empty else 'n/a'}"
)
history_chart = history[["date", "sales"]].rename(columns={"sales": "units"})
history_chart["series"] = "Actual"
future_chart = future[["forecast_date", "predicted_demand", "lower_confidence_bound", "upper_confidence_bound"]].rename(
    columns={"forecast_date": "date", "predicted_demand": "units"}
)
future_chart["series"] = "Forecast"
combined = history_chart[["date", "units", "series"]]
combined = __import__("pandas").concat([combined, future_chart[["date", "units", "series"]]], ignore_index=True)
st.plotly_chart(px.line(combined, x="date", y="units", color="series", title="Recent actuals and 28-day forecast", color_discrete_sequence=PALETTE), width="stretch")
if not future.empty:
    band = future_chart.copy()
    st.plotly_chart(
        px.line(band, x="date", y=["units", "lower_confidence_bound", "upper_confidence_bound"], title="Forecast interval"),
        width="stretch",
    )
    st.caption("Intervals use the one-step validation residual scaled by the square root of the horizon day. They are approximate.")

if metrics:
    rows = [{"model": name, **values} for name, values in metrics["models"].items() if isinstance(values, dict)]
    st.subheader("Holdout comparison")
    st.dataframe(rows, width="stretch")
    st.caption(metrics["notes"][0] if metrics.get("notes") else "Offline holdout.")

try:
    chosen = None if model_name == "selected" else model_name
    if model_name == "selected" and metrics:
        chosen = metrics.get("selected_model")
    backtest = data.backtest(product_id=product_id, store_id=store_id, model_name=chosen)
    if not backtest.empty:
        long = backtest.melt(id_vars=["date"], value_vars=["actual", "predicted"], var_name="series", value_name="units")
        st.plotly_chart(px.line(long, x="date", y="units", color="series", title=f"Holdout actual vs {chosen}", color_discrete_sequence=PALETTE), width="stretch")
except Exception as exc:
    st.info(f"Holdout chart is unavailable for this selection: {exc}")
