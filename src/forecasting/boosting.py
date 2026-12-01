"""Shared gradient-boosting training utilities for LightGBM and XGBoost."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.common.exceptions import ModelTrainingError
from src.features.time_series_features import CATEGORICAL_FEATURES, MODEL_FEATURES, NUMERIC_FEATURES


@dataclass
class CategoryEncoder:
    """Integer encoder fitted on the training period only."""

    maps: dict[str, dict[str, int]] = field(default_factory=dict)

    def fit(self, frame: pd.DataFrame) -> "CategoryEncoder":
        self.maps = {}
        for column in CATEGORICAL_FEATURES:
            values = sorted(frame[column].astype(str).fillna("UNKNOWN").unique().tolist())
            self.maps[column] = {value: index for index, value in enumerate(values)}
        return self

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        data: dict[str, Any] = {}
        for column in NUMERIC_FEATURES:
            data[column] = pd.to_numeric(frame[column], errors="coerce").astype(float)
        for column in CATEGORICAL_FEATURES:
            if column not in self.maps:
                raise ModelTrainingError(f"Encoder has not been fitted for {column}")
            mapped = frame[column].astype(str).map(self.maps[column]).fillna(-1)
            data[column] = mapped.astype(int)
        return pd.DataFrame(data, index=frame.index)[MODEL_FEATURES]


@dataclass
class DemandForecaster:
    """One-step demand model with the metadata required for recursive forecasts."""

    backend: str
    model: Any
    encoder: CategoryEncoder
    residual_std: float
    model_version: str
    feature_columns: list[str] = field(default_factory=lambda: list(MODEL_FEATURES))
    metadata: dict[str, Any] = field(default_factory=dict)

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        matrix = self.encoder.transform(frame)
        raw = np.asarray(self.model.predict(matrix), dtype=float)
        return np.clip(raw, 0, None)

    def save(self, path: str) -> None:
        joblib.dump(self, path)

    @staticmethod
    def load(path: str) -> "DemandForecaster":
        model = joblib.load(path)
        if not isinstance(model, DemandForecaster):
            raise ModelTrainingError(f"Artifact at {path} is not a DemandForecaster")
        return model


def trainable_rows(frame: pd.DataFrame) -> pd.DataFrame:
    """Drop rows whose features are not fully known."""
    required = [column for column in MODEL_FEATURES if column in frame.columns]
    cleaned = frame.dropna(subset=required + ["sales"]).copy()
    return cleaned
