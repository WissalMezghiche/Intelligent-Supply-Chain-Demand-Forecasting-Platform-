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

from dashboard.common import PALETTE, get_context, guard
from dashboard.theme import apply_theme

apply_theme()
settings, data = get_context()
st.title("Model monitoring")
st.info(
    "This page shows the offline holdout evaluation and the local experiment ledger. "
    "Historical production predictions are not available, so no drift score is shown."
)
metrics = guard(data.model_metrics)
rows = []
for name, values in metrics.get("models", {}).items():
    if isinstance(values, dict):
        rows.append({"model": name, **values})
frame = pd.DataFrame(rows)
left, right = st.columns(2)
left.metric("Selected model", metrics.get("selected_model") or "n/a")
right.metric("Holdout start", metrics.get("holdout_start") or "n/a")
if not frame.empty and "wape" in frame.columns:
    st.plotly_chart(px.bar(frame, x="model", y="wape", title="Holdout WAPE (lower is better)", color_discrete_sequence=PALETTE), width="stretch")
st.dataframe(frame, width="stretch", hide_index=True)
for note in metrics.get("notes", []):
    st.caption(note)
experiments = data.experiments()
st.subheader("Experiment ledger")
if experiments:
    st.dataframe(pd.DataFrame(experiments), width="stretch", hide_index=True)
else:
    st.write("No experiment records yet.")
selection_path = settings.resolve("models") / "selected_model.json"
if selection_path.exists():
    st.subheader("Selected artifact")
    st.json(json.loads(selection_path.read_text(encoding="utf-8")))
st.caption(f"Artifacts live under {settings.resolve('models')} and {settings.resolve('metrics')}.")
