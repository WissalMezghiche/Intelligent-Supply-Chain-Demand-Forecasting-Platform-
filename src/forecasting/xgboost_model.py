"""XGBoost demand model.

XGBoost is the alternative one-step forecaster. It uses the same features and
the same recursive multi-step strategy as LightGBM. If the package cannot be
imported or training fails, the pipeline records the failure and continues
with the models that succeeded.
"""

from __future__ import annotations

import pandas as pd

from src.common.config import Settings, n_jobs
from src.common.exceptions import ModelTrainingError
from src.forecasting.boosting import CategoryEncoder, DemandForecaster
from src.forecasting.lightgbm_model import _residual_std


def train_xgboost(
    train_frame: pd.DataFrame,
    validation_frame: pd.DataFrame,
    settings: Settings,
    model_version: str,
) -> DemandForecaster:
    """Fit an XGBoost regressor with early stopping on the validation window."""
    try:
        import xgboost as xgb
    except ImportError as exc:
        raise ModelTrainingError(
            "XGBoost is not installed. The LightGBM model can still be used. "
            "Install requirements.txt to enable XGBoost."
        ) from exc

    encoder = CategoryEncoder().fit(train_frame)
    x_train = encoder.transform(train_frame)
    y_train = train_frame["sales"].to_numpy(dtype=float)
    x_valid = encoder.transform(validation_frame)
    y_valid = validation_frame["sales"].to_numpy(dtype=float)
    profile = settings.profile
    model = xgb.XGBRegressor(
        n_estimators=int(profile.xgb_n_estimators),
        learning_rate=float(profile.xgb_learning_rate),
        max_depth=int(profile.xgb_max_depth),
        subsample=0.8,
        colsample_bytree=0.8,
        objective="reg:squarederror",
        random_state=int(settings.random_seed),
        n_jobs=n_jobs(),
        tree_method="hist",
        early_stopping_rounds=15,
    )
    model.fit(x_train, y_train, eval_set=[(x_valid, y_valid)], verbose=False)
    residual_std = _residual_std(model.predict(x_valid), y_valid)
    best_iteration = int(getattr(model, "best_iteration", 0) or 0)
    return DemandForecaster(
        backend="xgboost",
        model=model,
        encoder=encoder,
        residual_std=residual_std,
        model_version=model_version,
        metadata={
            "backend": "xgboost",
            "n_estimators": int(profile.xgb_n_estimators),
            "best_iteration": best_iteration,
            "train_rows": int(len(train_frame)),
            "validation_rows": int(len(validation_frame)),
        },
    )
