"""Executive overview calculated from the loaded Gold tables."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import plotly.express as px
import streamlit as st

from dashboard.common import PALETTE, get_context, guard, money
from dashboard.theme import apply_theme

apply_theme()
settings, data = get_context()
summary = guard(data.sales_summary)
st.title("Executive overview")
st.caption(
    f"History {summary['history_start']} to {summary['history_end']} · "
    f"source {summary['data_source']} · figures are calculated from the Parquet outputs"
)

columns = st.columns(4)
columns[0].metric("Revenue", money(summary["total_revenue"], summary["currency"]))
columns[1].metric("Sales volume", f"{summary['total_sales_volume']:,.0f}")
columns[2].metric("Inventory value", money(summary["total_inventory_value"], summary["currency"]))
columns[3].metric("Products at risk", f"{summary['products_at_risk']}")
columns = st.columns(4)
columns[0].metric("Products", summary["product_count"])
columns[1].metric("Warehouses", summary["warehouse_count"])
accuracy = summary["forecast_accuracy"]
columns[2].metric("Holdout accuracy (1 − WAPE)", "Not available" if accuracy is None else f"{accuracy:.1%}")
columns[3].metric("Optimised operational cost", money(summary["estimated_operational_cost"], summary["currency"]))

trend = guard(data.sales_trend)
left, right = st.columns(2)
with left:
    st.plotly_chart(px.line(trend, x="date", y="sales_volume", title="Sales volume", color_discrete_sequence=PALETTE), width="stretch")
with right:
    st.plotly_chart(px.line(trend, x="date", y="revenue", title="Revenue", color_discrete_sequence=PALETTE[1:]), width="stretch")

categories = guard(data.category_performance)
left, right = st.columns(2)
with left:
    st.plotly_chart(px.bar(categories, x="category", y="revenue", title="Revenue by category", color_discrete_sequence=PALETTE), width="stretch")
with right:
    positions = guard(lambda: data.inventory_positions())
    counts = positions["risk_level"].value_counts().rename_axis("risk_level").reset_index(name="positions")
    st.plotly_chart(px.bar(counts, x="risk_level", y="positions", title="Stockout risk", color="risk_level", color_discrete_sequence=PALETTE), width="stretch")

st.caption("Sources: " + ", ".join(summary["sources"]) + ". Sample operational data is synthetic.")
