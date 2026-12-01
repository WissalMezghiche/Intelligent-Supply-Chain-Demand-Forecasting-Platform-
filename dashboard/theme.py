"""Visual theme for the control-tower dashboard."""

from __future__ import annotations

import streamlit as st

CSS = """
<style>
    .stApp { background: #F3F6F6; }
    [data-testid="stSidebar"] { background: #0E1C2F; }
    [data-testid="stSidebar"] * { color: #E7EEF2; }
    .block-container { padding-top: 1.4rem; padding-bottom: 2rem; max-width: 1280px; }
    h1 { letter-spacing: -0.03em; font-weight: 650; }
    .sc-card {
        background: white;
        border: 1px solid #E2E8EA;
        border-radius: 14px;
        padding: 0.9rem 1rem 0.4rem 1rem;
        box-shadow: 0 1px 2px rgba(16, 24, 40, 0.04);
    }
    .sc-note { color: #52606D; font-size: 0.92rem; }
</style>
"""


def apply_theme() -> None:
    st.markdown(CSS, unsafe_allow_html=True)
