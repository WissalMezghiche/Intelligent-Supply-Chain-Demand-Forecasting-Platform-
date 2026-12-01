"""Offline model evaluation. This is not live production monitoring."""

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
    "Model monitoring",
    "Offline holdout evaluation and the local experiment ledger.",
)
callout(
    "This page shows the offline holdout evaluation and the local experiment ledger. Historical production predictions are not available, so no drift score is shown."
)
metrics = guard(data.model_metrics)
rows = []
for name, values in metrics.get("models", {}).items():
    if isinstance(values, dict):
        rows.append({"model": name, **values})
frame = pd.DataFrame(rows)
kpis(
    [
        ("Selected model", metrics.get("selected_model") or "n/a", "info"),
        ("Holdout start", metrics.get("holdout_start") or "n/a"),
    ]
)
if not frame.empty and "wape" in frame.columns:
    chart = px.bar(frame, x="model", y="wape", title="Holdout WAPE (lower is better)", color_discrete_sequence=PALETTE)
    chart.update_traces(marker_color=["#0F6E56" if model == metrics.get("selected_model") else "#1F4E79" for model in frame["model"]])
    show_chart(chart, height=320)
section("Holdout metrics")
show_table(frame, height=280)
for note in metrics.get("notes", []):
    st.caption(note)
experiments = data.experiments()
section("Experiment ledger")
if experiments:
    show_table(pd.DataFrame(experiments), height=240)
else:
    st.caption("No experiment records yet.")
selection_path = settings.resolve("models") / "selected_model.json"
if selection_path.exists():
    section("Selected artifact")
    st.json(json.loads(selection_path.read_text(encoding="utf-8")))
st.caption(f"Artifacts live under {settings.resolve('models')} and {settings.resolve('metrics')}.")
