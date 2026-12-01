"""Pytest helpers."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pandas as pd

from src.common.config import load_settings


def isolated_settings(root: Path, **profile_overrides):
    """Point a real configuration at a temporary directory and shrink the profile."""
    base = load_settings()
    overrides = {
        "n_products": 4,
        "n_stores": 2,
        "n_suppliers": 2,
        "n_days": 120,
        "max_series": 8,
        "train_max_rows": 5000,
        "lgb_n_estimators": 20,
        "xgb_n_estimators": 20,
        "lgb_num_leaves": 15,
        "lgb_min_child_samples": 5,
        "walk_forward_origins": 1,
        "optimizer_time_limit_seconds": 5,
    }
    overrides.update(profile_overrides)
    profile = replace(base.profile, **overrides)
    settings = replace(
        base,
        project_root=root,
        profile=profile,
        profile_name="test",
        forecast_horizon=14,
        procurement_budget=20000.0,
    )
    settings.ensure_directories()
    return settings


def write_frame(root: Path, layer: str, name: str, frame: pd.DataFrame) -> None:
    path = root / "data" / layer
    path.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path / f"{name}.parquet", index=False)
