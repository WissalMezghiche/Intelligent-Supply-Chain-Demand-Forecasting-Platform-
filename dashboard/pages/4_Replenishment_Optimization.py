"""Replenishment quantities, constraints and a recalculable scenario."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.common import PALETTE, get_context, guard, money, records
from dashboard.theme import apply_theme
from src.optimization.scenarios import run_optimization

apply_theme()
settings, data = get_context()
st.title("Replenishment optimization")
recommendations = guard(lambda: data.recommendations(limit=5000))
positive = recommendations.loc[recommendations["recommended_quantity"] > 0]
method = recommendations["method"].iloc[0] if not recommendations.empty else "n/a"
optimal = bool(recommendations["optimal"].iloc[0]) if not recommendations.empty else False
st.caption(f"Method: {method}. Optimal flag: {optimal}. A heuristic is not a proven optimum.")
columns = st.columns(3)
columns[0].metric("Lines to order", int((recommendations["recommended_quantity"] > 0).sum()))
columns[1].metric("Purchase cost", money(float(positive["estimated_purchase_cost"].sum()) if not positive.empty else 0, settings.currency))
columns[2].metric("Suppliers involved", int(positive["supplier_id"].nunique()) if not positive.empty else 0)
st.dataframe(
    records(
        recommendations[
            [
                "product_name",
                "warehouse_id",
                "supplier_name",
                "recommended_quantity",
                "reorder_point_quantity",
                "estimated_purchase_cost",
                "risk_level",
                "method",
            ]
        ].head(200)
    ),
    width="stretch",
    hide_index=True,
)

st.subheader("Scenario")
form = st.columns(4)
budget = form[0].number_input("Procurement budget", min_value=0.0, value=float(settings.procurement_budget), step=1000.0)
lead_delta = form[1].number_input("Lead time change (days)", min_value=-5, max_value=30, value=0, step=1)
penalty = form[2].number_input("Stockout penalty per unit", min_value=0.0, value=float(settings.stockout_penalty_per_unit), step=1.0)
holding = form[3].number_input("Holding cost per unit-day", min_value=0.0, value=float(settings.holding_cost_per_unit_day), step=0.01, format="%.3f")
if st.button("Recalculate scenario", type="primary"):
    with st.spinner("Solving the replenishment model"):
        result = run_optimization(
            settings,
            scenario={
                "procurement_budget": budget,
                "lead_time_delta_days": int(lead_delta),
                "stockout_penalty_per_unit": penalty,
                "holding_cost_per_unit_day": holding,
            },
            save=False,
        )
    st.session_state["scenario_result"] = result

result = st.session_state.get("scenario_result")
if result:
    st.write(f"Solver status: {result['status']}. Method: {result['method']}.")
    if result.get("note"):
        st.info(result["note"])
    comparison = pd.DataFrame(result["policy_comparison"])
    st.plotly_chart(
        px.bar(comparison, x="policy", y="total_operational_cost", title="Simulated operational cost", color_discrete_sequence=PALETTE),
        width="stretch",
    )
    st.dataframe(comparison, width="stretch", hide_index=True)
    st.caption("Simulation uses the forecast path. It does not place a purchase order.")
else:
    comparison_path = settings.resolve("reports") / "policy_comparison.json"
    if comparison_path.exists():
        comparison = pd.read_json(comparison_path)
        st.plotly_chart(px.bar(comparison, x="policy", y="total_operational_cost", title="Saved policy comparison", color_discrete_sequence=PALETTE), width="stretch")
        st.dataframe(comparison, width="stretch", hide_index=True)
