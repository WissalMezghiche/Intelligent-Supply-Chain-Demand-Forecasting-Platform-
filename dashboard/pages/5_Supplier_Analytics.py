"""Synthetic supplier performance. The page says the suppliers are simulated."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.common import PALETTE, callout, get_context, guard, kpis, page_header, section, show_chart, show_table
from dashboard.theme import apply_theme

apply_theme()
settings, data = get_context()
page_header(
    "Supplier analytics",
    "Delivery reliability and risk for the sample supplier network.",
)
callout(
    "Supplier names, lead times, purchase orders and on-time rates in sample mode are synthetic. They are not a real supplier scorecard.",
    tone="warn",
)
frame = guard(lambda: data.supplier_performance())
left, right = st.columns(2)
with left:
    on_time = px.bar(
        frame,
        x="supplier_name",
        y="on_time_delivery_rate",
        title="On-time delivery rate",
        color_discrete_sequence=PALETTE,
    )
    if "on_time_delivery_rate" in frame.columns and not frame.empty and float(frame["on_time_delivery_rate"].max()) <= 1.5:
        on_time.update_yaxes(tickformat=".0%")
    show_chart(on_time)
with right:
    if "supplier_risk_score" in frame.columns:
        show_chart(
            px.bar(
                frame,
                x="supplier_name",
                y="supplier_risk_score",
                title="Supplier risk score",
                color_discrete_sequence=[PALETTE[3]],
            )
        )
columns = [
    column
    for column in [
        "supplier_name",
        "country",
        "average_delivery_days",
        "average_delay_days",
        "on_time_delivery_rate",
        "supplier_risk_score",
        "supplier_risk_level",
        "total_procurement_cost",
    ]
    if column in frame.columns
]
show_table(frame[columns])
report_path = settings.resolve("reports") / "supplier_analytics.json"
if report_path.exists():
    report = json.loads(report_path.read_text(encoding="utf-8"))
    section("Flags")
    kpis(
        [
            ("Single-source products", f"{report['summary']['single_source_products']:,}", "warn"),
            ("Volatile series", f"{report['summary']['volatile_products']:,}", "info"),
            ("Warehouses with thin cover", f"{report['summary']['thin_warehouses']:,}", "bad"),
        ]
    )
    show_table(pd.DataFrame(report["flags"]["warehouses_with_insufficient_inventory"]), height=280)
st.caption("Risk score = late-delivery component + delay component + reliability component. See docs/methodology.md.")
