"""Visual theme for the control-tower dashboard."""

from __future__ import annotations

import streamlit as st

CSS = """
<style>
    .stApp {
        background:
            radial-gradient(1200px 420px at 100% -10%, rgba(15, 110, 86, 0.08), transparent 55%),
            #F4F7F7;
        color: #1B2430;
        font-family: "Segoe UI", "Helvetica Neue", sans-serif;
    }
    [data-testid="stHeader"] {
        background: rgba(244, 247, 247, 0.88);
        backdrop-filter: blur(10px);
    }
    [data-testid="stSidebar"] {
        background: #0E1C2F;
        border-right: 0;
    }
    [data-testid="stSidebar"] [data-testid="stSidebarNavLink"],
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] span,
    [data-testid="stSidebar"] label {
        color: #E7EEF2;
    }
    [data-testid="stSidebarNav"] {
        padding-top: 0.2rem;
    }
    [data-testid="stSidebarNavLink"] {
        border-radius: 10px;
        padding: 0.48rem 0.72rem;
        margin-bottom: 0.12rem;
    }
    [data-testid="stSidebarNavLink"]:hover {
        background: rgba(255, 255, 255, 0.06);
    }
    [data-testid="stSidebarNavLink"][aria-current="page"] {
        background: #0F6E56;
        color: #FFFFFF;
    }
    .block-container {
        padding-top: 1.15rem;
        padding-bottom: 2.4rem;
        max-width: 1240px;
    }
    .sc-brand {
        display: flex;
        gap: 0.75rem;
        align-items: center;
        padding: 0.2rem 0.35rem 1rem;
        margin-bottom: 0.35rem;
        border-bottom: 1px solid rgba(231, 238, 242, 0.12);
    }
    .sc-mark {
        width: 36px;
        height: 36px;
        border-radius: 10px;
        background: #0F6E56;
        color: white;
        display: grid;
        place-items: center;
        font-weight: 700;
        letter-spacing: -0.04em;
    }
    .sc-brand-name {
        color: #FFFFFF;
        font-weight: 700;
        letter-spacing: -0.03em;
        line-height: 1.1;
    }
    .sc-brand-sub {
        color: #A9BCC8;
        font-size: 0.78rem;
        margin-top: 0.12rem;
    }
    .sc-header { margin: 0 0 0.85rem; }
    .sc-eyebrow {
        color: #0F6E56;
        font-size: 0.75rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        margin: 0 0 0.25rem;
    }
    .sc-header h1 {
        color: #0E1C2F;
        letter-spacing: -0.035em;
        font-weight: 700;
        font-size: 2rem;
        line-height: 1.1;
        margin: 0;
    }
    .sc-note { color: #52606D; font-size: 0.95rem; margin: 0.4rem 0 0; }
    .sc-section {
        color: #0E1C2F;
        font-size: 1.15rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        margin: 1.1rem 0 0.45rem;
    }
    .sc-kpis {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
        gap: 0.75rem;
        margin: 0.15rem 0 1rem;
    }
    .sc-kpi {
        background: #FFFFFF;
        border: 1px solid #E2E8EA;
        border-top: 3px solid #0F6E56;
        border-radius: 14px;
        padding: 0.85rem 1rem 0.8rem;
        box-shadow: 0 1px 2px rgba(16, 24, 40, 0.04);
        min-width: 0;
    }
    .sc-kpi.tone-warn { border-top-color: #C47B2B; }
    .sc-kpi.tone-bad { border-top-color: #8C3A4B; }
    .sc-kpi.tone-info { border-top-color: #1F4E79; }
    .sc-kpi-label {
        color: #52606D;
        font-size: 0.74rem;
        font-weight: 700;
        letter-spacing: 0.045em;
        text-transform: uppercase;
        margin: 0;
    }
    .sc-kpi-value {
        color: #0E1C2F;
        font-size: 1.42rem;
        font-weight: 700;
        letter-spacing: -0.03em;
        line-height: 1.25;
        margin: 0.28rem 0 0;
        font-variant-numeric: tabular-nums;
        overflow-wrap: anywhere;
    }
    .sc-callout {
        background: #FFFFFF;
        border: 1px solid #E2E8EA;
        border-left: 4px solid #1F4E79;
        border-radius: 12px;
        color: #1B2430;
        padding: 0.75rem 0.9rem;
        margin: 0.2rem 0 0.9rem;
        font-size: 0.94rem;
    }
    .sc-callout.tone-warn { border-left-color: #C47B2B; background: #FFF9F2; }
    div[data-testid="stMetric"] {
        background: #FFFFFF;
        border: 1px solid #E2E8EA;
        border-radius: 14px;
        padding: 0.7rem 0.85rem;
    }
    div.stButton > button {
        border-radius: 10px;
        border: 1px solid #D5DEE2;
        background: #FFFFFF;
        color: #0E1C2F;
        font-weight: 600;
        white-space: normal;
        height: auto;
        min-height: 2.45rem;
        line-height: 1.35;
        padding: 0.55rem 0.9rem;
    }
    button[data-testid="stBaseButton-primary"] {
        background: #0F6E56;
        color: #FFFFFF;
        border-color: #0F6E56;
    }
    [data-testid="stDataFrame"] {
        border: 1px solid #E2E8EA;
        border-radius: 12px;
        overflow: hidden;
        background: #FFFFFF;
    }
    [data-testid="stCaptionContainer"] { color: #52606D; }
</style>
"""


def apply_theme() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def brand() -> None:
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
