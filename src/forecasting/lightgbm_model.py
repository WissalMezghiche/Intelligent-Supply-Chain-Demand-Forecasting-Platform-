"""LightGBM demand model.

LightGBM is the primary forecaster. It predicts one day ahead from lag and
calendar features. Multi-day forecasts are produced recursively by
src.forecasting.prediction.
"""

from __future__ import annotations

import pandas as pd

from src.common.config import Settings, n_jobs
from src.common.exceptions import ModelTrainingError
from src.features.time_series_features import CATEGORICAL_FEATURES
from src.forecasting.boosting import CategoryEncoder, DemandForecaster


def train_lightgbm(
    train_frame: pd.DataFrame,
    validation_frame: pd.DataFrame,
    settings: Settings,
    model_version: str,
) -> DemandForecaster:
    """Fit a LightGBM regressor with early stopping on the validation window."""
    try:
        import lightgbm as lgb
    except ImportError as exc:
        raise ModelTrainingError(
            "LightGBM is not installed. Install requirements.txt in the project virtual environment."
        ) from exc

    encoder = CategoryEncoder().fit(train_frame)
    x_train = encoder.transform(train_frame)
    y_train = train_frame["sales"].to_numpy(dtype=float)
    x_valid = encoder.transform(validation_frame)
    y_valid = validation_frame["sales"].to_numpy(dtype=float)
    profile = settings.profile
    model = lgb.LGBMRegressor(
        n_estimators=int(profile.lgb_n_estimators),
        learning_rate=float(profile.lgb_learning_rate),
        num_leaves=int(profile.lgb_num_leaves),
        min_child_samples=int(profile.lgb_min_child_samples),
        subsample=0.8,
        colsample_bytree=0.8,
        objective="regression",
        random_state=int(settings.random_seed),
        n_jobs=n_jobs(),
        verbose=-1,
    )
    model.fit(
        x_train,
        y_train,
        eval_X=x_valid,
        eval_y=y_valid,
        eval_metric="l1",
        categorical_feature=CATEGORICAL_FEATURES,
        callbacks=[lgb.early_stopping(15, verbose=False), lgb.log_evaluation(0)],
    )
    residual_std = _residual_std(model.predict(x_valid), y_valid)
    return DemandForecaster(
        backend="lightgbm",
        model=model,
        encoder=encoder,
        residual_std=residual_std,
        model_version=model_version,
        metadata={
            "backend": "lightgbm",
            "n_estimators": int(profile.lgb_n_estimators),
            "best_iteration": int(getattr(model, "best_iteration_", 0) or 0),
            "train_rows": int(len(train_frame)),
            "validation_rows": int(len(validation_frame)),
        },
    )


def _residual_std(predicted: object, actual: object) -> float:
    import numpy as np

    error = np.asarray(actual, dtype=float) - np.clip(np.asarray(predicted, dtype=float), 0, None)
    if len(error) < 2:
        return 0.0
    return float(np.std(error, ddof=1))
