"""Supply chain control tower entry point."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from dashboard.theme import apply_theme

st.set_page_config(
    page_title="Supply Chain Control Tower",
    page_icon=":material/inventory:",
    layout="wide",
    initial_sidebar_state="expanded",
)
apply_theme()
st.sidebar.markdown(
    """
    <div class="sc-brand">
        <div class="sc-mark">H</div>
        <div>
            <div class="sc-brand-name">Helios</div>
            <div class="sc-brand-sub">Supply control tower</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

PAGES = [
    st.Page("pages/1_Executive_Overview.py", title="Executive Overview", default=True),
    st.Page("pages/2_Demand_Forecasting.py", title="Demand Forecasting"),
    st.Page("pages/3_Inventory_Intelligence.py", title="Inventory Intelligence"),
    st.Page("pages/4_Replenishment_Optimization.py", title="Replenishment"),
    st.Page("pages/5_Supplier_Analytics.py", title="Supplier Analytics"),
    st.Page("pages/6_AI_Copilot.py", title="AI Copilot"),
    st.Page("pages/7_Model_Monitoring.py", title="Model Monitoring"),
]

st.navigation(PAGES).run()
