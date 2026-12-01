"""Shared dashboard helpers. Business calculations stay in src/."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.common.config import Settings, load_settings
from src.common.exceptions import DataNotAvailableError
from src.serving.queries import PlatformData

PALETTE = ["#0F6E56", "#1F4E79", "#C47B2B", "#8C3A4B", "#3D6B8C", "#5C6B73"]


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
