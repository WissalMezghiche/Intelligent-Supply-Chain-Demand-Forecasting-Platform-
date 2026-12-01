"""Shared dashboard helpers. Business calculations stay in src/."""

from __future__ import annotations

import html
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.common.config import Settings, load_settings
from src.common.exceptions import DataNotAvailableError
from src.serving.queries import PlatformData

PALETTE = ["#0F6E56", "#1F4E79", "#C47B2B", "#8C3A4B", "#3D6B8C", "#5C6B73"]
RISK_COLORS = {
    "LOW": "#0F6E56",
    "MEDIUM": "#C47B2B",
    "HIGH": "#B4532A",
    "CRITICAL": "#8C3A4B",
}
RISK_ORDER = ["LOW", "MEDIUM", "HIGH", "CRITICAL"]
SERIES_COLORS = {
    "Actual": "#1F4E79",
    "Forecast": "#0F6E56",
    "actual": "#1F4E79",
    "predicted": "#C47B2B",
}


@st.cache_resource(show_spinner=False)
def get_context() -> tuple[Settings, PlatformData]:
    settings = load_settings()
    return settings, PlatformData(settings)


def guard(loader):
    """Run a data load and stop the page with the real error if artifacts are missing."""
    try:
        return loader()
    except DataNotAvailableError as exc:
        st.warning(str(exc))
        st.stop()


def records(frame: pd.DataFrame) -> pd.DataFrame:
    copied = frame.copy()
    for column in copied.columns:
        if str(copied[column].dtype).startswith("datetime"):
            copied[column] = copied[column].dt.date
    return copied


def money(value: float | None, currency: str) -> str:
    if value is None:
        return "Not available"
    return f"{value:,.0f} {currency}"


def page_header(title: str, subtitle: str, eyebrow: str = "Helios Retail Europe") -> None:
    st.markdown(
        f"""
        <header class="sc-header">
            <p class="sc-eyebrow">{html.escape(eyebrow)}</p>
            <h1>{html.escape(title)}</h1>
            <p class="sc-note">{html.escape(subtitle)}</p>
        </header>
        """,
        unsafe_allow_html=True,
    )


def section(title: str) -> None:
    st.markdown(f'<h2 class="sc-section">{html.escape(title)}</h2>', unsafe_allow_html=True)


def kpis(items: list[tuple]) -> None:
    """Render wrapping metric cards. Each item is (label, value) or (label, value, tone)."""
    cards = []
    for item in items:
        label, value = item[0], item[1]
        tone = item[2] if len(item) > 2 and item[2] else ""
        tone_class = f" tone-{tone}" if tone else ""
        cards.append(
            "<article class=\"sc-kpi"
            + tone_class
            + "\">"
            + f'<p class="sc-kpi-label">{html.escape(str(label))}</p>'
            + f'<p class="sc-kpi-value">{html.escape(str(value))}</p>'
            + "</article>"
        )
    st.markdown(f'<div class="sc-kpis">{"".join(cards)}</div>', unsafe_allow_html=True)


def callout(text: str, tone: str = "info") -> None:
    st.markdown(
        f'<div class="sc-callout tone-{html.escape(tone)}">{html.escape(text)}</div>',
        unsafe_allow_html=True,
    )


def style_figure(figure: go.Figure, height: int = 340) -> go.Figure:
    figure.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "Segoe UI, Helvetica Neue, sans-serif", "color": "#1B2430", "size": 13},
        title={"font": {"size": 16, "color": "#0E1C2F"}, "x": 0, "xanchor": "left"},
        margin={"l": 8, "r": 8, "t": 52, "b": 8},
        height=height,
        legend={"orientation": "h", "y": 1.14, "x": 0, "title": ""},
        hovermode="x unified",
    )
    figure.update_xaxes(showgrid=False, zeroline=False, title=None)
    figure.update_yaxes(gridcolor="#E6ECEE", zeroline=False, title=None)
    return figure


def show_chart(figure: go.Figure, height: int = 340) -> None:
    st.plotly_chart(style_figure(figure, height=height), width="stretch", config={"displayModeBar": False})


def show_table(frame: pd.DataFrame, height: int = 460) -> None:
    view = records(frame)
    view.columns = [" ".join(str(column).split("_")).capitalize() for column in view.columns]
    styler = view.style
    if "Risk level" in view.columns:
        styler = styler.map(_risk_cell, subset=["Risk level"])
    st.dataframe(styler, width="stretch", hide_index=True, height=height)


def _risk_cell(value: object) -> str:
    colors = {
        "LOW": "background-color: #E7F3EF; color: #0F6E56",
        "MEDIUM": "background-color: #F8F1E4; color: #8A5A1E",
        "HIGH": "background-color: #F8EBE4; color: #8C3A22",
        "CRITICAL": "background-color: #F8E8EC; color: #8C3A4B",
    }
    return colors.get(str(value), "")


def demand_figure(history: pd.DataFrame, future: pd.DataFrame) -> go.Figure:
    """Actual history plus the forward forecast and its approximate interval."""
    figure = go.Figure()
    if not future.empty:
        figure.add_trace(
            go.Scatter(
                x=future["date"],
                y=future["upper_confidence_bound"],
                line={"width": 0},
                hoverinfo="skip",
                showlegend=False,
            )
        )
        figure.add_trace(
            go.Scatter(
                x=future["date"],
                y=future["lower_confidence_bound"],
                fill="tonexty",
                fillcolor="rgba(15, 110, 86, 0.16)",
                line={"width": 0},
                name="Approximate interval",
                hoverinfo="skip",
            )
        )
        figure.add_trace(
            go.Scatter(
                x=future["date"],
                y=future["units"],
                name="Forecast",
                line={"color": SERIES_COLORS["Forecast"], "width": 2.6},
            )
        )
    figure.add_trace(
        go.Scatter(
            x=history["date"],
            y=history["units"],
            name="Actual",
            line={"color": SERIES_COLORS["Actual"], "width": 2.4},
        )
    )
    figure.update_layout(title="Recent actuals and 28-day forecast")
    return figure
