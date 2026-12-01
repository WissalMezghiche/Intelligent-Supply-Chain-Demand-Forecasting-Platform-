"""Inventory position, safety stock, reorder point and stockout risk."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import plotly.express as px
import streamlit as st

from dashboard.common import RISK_COLORS, RISK_ORDER, get_context, guard, kpis, page_header, show_chart, show_table
from dashboard.theme import apply_theme

apply_theme()
_settings, data = get_context()
page_header(
    "Inventory intelligence",
    "Safety stock, reorder point and stockout risk for the current synthetic inventory position.",
)
frame = guard(lambda: data.inventory_positions())
with st.container(border=True):
    filters = st.columns(4)
    category = filters[0].selectbox("Category", ["All", *sorted(frame["category"].dropna().astype(str).unique())])
    warehouse = filters[1].selectbox("Warehouse", ["All", *sorted(frame["warehouse_id"].dropna().astype(str).unique())])
    risk = filters[2].selectbox("Risk", ["All", *RISK_ORDER])
    product = filters[3].text_input("Product contains")
view = frame.copy()
if category != "All":
    view = view.loc[view["category"] == category]
if warehouse != "All":
    view = view.loc[view["warehouse_id"] == warehouse]
if risk != "All":
    view = view.loc[view["risk_level"] == risk]
if product:
    mask = view["product_name"].astype(str).str.contains(product, case=False) | view["product_id"].astype(str).str.contains(product, case=False)
    view = view.loc[mask]

high_or_critical = int(view["risk_level"].isin(["HIGH", "CRITICAL"]).sum()) if not view.empty else 0
kpis(
    [
        ("Positions", f"{len(view):,}"),
        ("Available units", f"{view['available_stock'].sum():,.0f}" if not view.empty else "0"),
        ("High or critical", f"{high_or_critical:,}", "bad" if high_or_critical else ""),
        ("Overstock", f"{(int(view['overstock'].sum()) if not view.empty else 0):,}", "warn"),
    ]
)
counts = view["risk_level"].value_counts().rename_axis("risk_level").reset_index(name="positions")
if not counts.empty:
    show_chart(
        px.bar(
            counts,
            x="risk_level",
            y="positions",
            title="Risk mix in the current filter",
            color="risk_level",
            color_discrete_map=RISK_COLORS,
            category_orders={"risk_level": RISK_ORDER},
        ),
        height=300,
    )
columns = [
    "product_name",
    "warehouse_id",
    "available_stock",
    "pipeline_stock",
    "calculated_safety_stock",
    "reorder_point",
    "days_of_inventory",
    "expected_stockout_date",
    "risk_level",
    "overstock",
]
show_table(view[columns] if not view.empty else view.reindex(columns=columns))
as_of = view["as_of_date"].iloc[0] if not view.empty else "n/a"
st.caption(
    f"As of {as_of}. Safety stock = Z × demand standard deviation × sqrt(lead time). "
    "Risk categories use the forecast path and open purchase orders. Inventory rows are synthetic."
)
