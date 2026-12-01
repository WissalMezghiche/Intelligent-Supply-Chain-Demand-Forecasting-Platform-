"""Executive overview calculated from the loaded Gold tables."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import plotly.express as px
import streamlit as st

from dashboard.common import PALETTE, RISK_COLORS, RISK_ORDER, get_context, guard, kpis, money, page_header, show_chart
from dashboard.theme import apply_theme

apply_theme()
settings, data = get_context()
summary = guard(data.sales_summary)
page_header(
    "Executive overview",
    (
        f"History {summary['history_start']} to {summary['history_end']} · "
        f"source {summary['data_source']} · figures are calculated from the Parquet outputs"
    ),
)
accuracy = summary["forecast_accuracy"]
kpis(
    [
        ("Revenue", money(summary["total_revenue"], summary["currency"])),
        ("Sales volume", f"{summary['total_sales_volume']:,.0f}"),
        ("Inventory value", money(summary["total_inventory_value"], summary["currency"]), "info"),
        ("Products at risk", f"{summary['products_at_risk']}", "bad"),
        ("Products", summary["product_count"]),
        ("Warehouses", summary["warehouse_count"]),
        ("Holdout accuracy (1 − WAPE)", "Not available" if accuracy is None else f"{accuracy:.1%}"),
        ("Optimised operational cost", money(summary["estimated_operational_cost"], summary["currency"])),
    ]
)

trend = guard(data.sales_trend)
left, right = st.columns(2)
with left:
    volume = px.line(trend, x="date", y="sales_volume", title="Sales volume", color_discrete_sequence=PALETTE)
    volume.update_traces(line={"width": 2.4})
    show_chart(volume)
with right:
    revenue = px.line(trend, x="date", y="revenue", title="Revenue", color_discrete_sequence=[PALETTE[1]])
    revenue.update_traces(line={"width": 2.4}, fill="tozeroy", fillcolor="rgba(31, 78, 121, 0.08)")
    show_chart(revenue)

categories = guard(data.category_performance)
left, right = st.columns(2)
with left:
    show_chart(px.bar(categories, x="category", y="revenue", title="Revenue by category", color_discrete_sequence=PALETTE))
with right:
    positions = guard(lambda: data.inventory_positions())
    counts = positions["risk_level"].value_counts().rename_axis("risk_level").reset_index(name="positions")
    show_chart(
        px.bar(
            counts,
            x="risk_level",
            y="positions",
            title="Stockout risk",
            color="risk_level",
            color_discrete_map=RISK_COLORS,
            category_orders={"risk_level": RISK_ORDER},
        )
    )

st.caption("Sources: " + ", ".join(summary["sources"]) + ". Sample operational data is synthetic.")
