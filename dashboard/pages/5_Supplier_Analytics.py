"""Synthetic supplier performance. The page says the suppliers are simulated."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import plotly.express as px
import streamlit as st

from dashboard.common import PALETTE, get_context, guard, records
from dashboard.theme import apply_theme

apply_theme()
settings, data = get_context()
st.title("Supplier analytics")
st.info("Supplier names, lead times, purchase orders and on-time rates in sample mode are synthetic. They are not a real supplier scorecard.")
frame = guard(lambda: data.supplier_performance())
left, right = st.columns(2)
with left:
    st.plotly_chart(px.bar(frame, x="supplier_name", y="on_time_delivery_rate", title="On-time delivery rate", color_discrete_sequence=PALETTE), width="stretch")
with right:
    if "supplier_risk_score" in frame.columns:
        st.plotly_chart(px.bar(frame, x="supplier_name", y="supplier_risk_score", title="Supplier risk score", color_discrete_sequence=PALETTE[3:]), width="stretch")
columns = [column for column in ["supplier_name", "country", "average_delivery_days", "average_delay_days", "on_time_delivery_rate", "supplier_risk_score", "supplier_risk_level", "total_procurement_cost"] if column in frame.columns]
st.dataframe(records(frame[columns]), width="stretch", hide_index=True)
report_path = settings.resolve("reports") / "supplier_analytics.json"
if report_path.exists():
    report = json.loads(report_path.read_text(encoding="utf-8"))
    st.subheader("Flags")
    st.write(f"Single-source products: {report['summary']['single_source_products']}")
    st.write(f"Volatile series (28-day CV ≥ 0.75): {report['summary']['volatile_products']}")
    st.write(f"Warehouses with thin cover: {report['summary']['thin_warehouses']}")
    st.dataframe(report["flags"]["warehouses_with_insufficient_inventory"], width="stretch", hide_index=True)
st.caption("Risk score = late-delivery component + delay component + reliability component. See docs/methodology.md.")
