"""Train, evaluate and select the demand-forecasting models."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.common.config import Settings
from src.common.exceptions import DataNotAvailableError, ModelTrainingError
from src.common.logging import get_logger
from src.features.time_series_features import add_time_series_features
from src.forecasting.baselines import baseline_predictions
from src.forecasting.boosting import DemandForecaster, trainable_rows
from src.forecasting.evaluation import panel_metrics
from src.forecasting.lightgbm_model import train_lightgbm
from src.forecasting.prediction import (
    attach_forecast_ids,
    build_forward_covariates,
    prediction_frame,
    recursive_forecast,
    summarise_prediction_run,
)
from src.forecasting.tracking import log_experiment
from src.forecasting.xgboost_model import train_xgboost

logger = get_logger(__name__)


def run_features(settings: Settings) -> dict[str, Any]:
    """Build the gold feature table from daily sales."""
    panel = load_model_panel(settings)
    features = add_time_series_features(panel)
    destination = settings.resolve("gold") / "demand_forecasting_features.parquet"
    features.to_parquet(destination, index=False)
    logger.info("Features rows=%s series=%s", len(features), features.groupby(["item_id", "store_id"]).ngroups)
    return {
        "rows": int(len(features)),
        "series": int(features.groupby(["item_id", "store_id"]).ngroups),
        "path": str(destination),
    }


def run_training(settings: Settings) -> dict[str, Any]:
    """Train LightGBM and XGBoost, score them on a final 28-day holdout, and select one model."""
    feature_path = settings.resolve("gold") / "demand_forecasting_features.parquet"
    if not feature_path.exists():
        run_features(settings)
    features = pd.read_parquet(feature_path)
    features["date"] = pd.to_datetime(features["date"])
    panel = load_model_panel(settings)
    split = time_split(features, settings.forecast_horizon)
    train = trainable_rows(split["train"])
    validation = trainable_rows(split["validation"])
    if train.empty or validation.empty:
        raise ModelTrainingError(
            "The time split did not leave both a training window and a validation window. "
            "Increase n_days or reduce the forecast horizon."
        )
    origin = pd.Timestamp(split["test_start"])
    horizon = settings.forecast_horizon
    history = panel.loc[panel["date"] < origin].copy()
    future = panel.loc[(panel["date"] >= origin) & (panel["date"] < origin + pd.Timedelta(days=horizon))].copy()
    train_history = panel.loc[panel["date"] < pd.Timestamp(split["validation_start"])].copy()

    prediction_frames: list[pd.DataFrame] = []
    metrics: dict[str, Any] = {}
    baselines = baseline_predictions(panel, origin, horizon)
    if not baselines.empty:
        prediction_frames.append(baselines)
        for name, frame in baselines.groupby("model_name"):
            metrics[str(name)] = panel_metrics(frame, train_history)

    trained: dict[str, DemandForecaster] = {}
    errors: dict[str, str] = {}
    version_stamp = pd.Timestamp.utcnow().strftime("%Y%m%d%H%M%S")
    trainers = (("lightgbm", train_lightgbm), ("xgboost", train_xgboost))
    for backend, trainer in trainers:
        version = f"{backend}-{version_stamp}"
        try:
            model = trainer(train, validation, settings, version)
            details = recursive_forecast(model, history, future)
            predictions = prediction_frame(details, future)
            scored = predictions.rename(columns={"forecast_date": "date", "predicted_demand": "predicted"})
            if scored["actual"].isna().all():
                raise ModelTrainingError(f"{backend} backtest did not match any holdout actuals")
            score = panel_metrics(scored, train_history)
            metrics[backend] = score
            trained[backend] = model
            prediction_frames.append(
                scored[["item_id", "store_id", "date", "actual", "predicted", "horizon_day", "model_name"]]
            )
            model_path = settings.resolve("models") / f"{backend}.joblib"
            model_path.parent.mkdir(parents=True, exist_ok=True)
            model.save(str(model_path))
            log_experiment(
                settings,
                {
                    "model_name": backend,
                    "model_version": version,
                    "profile": settings.profile_name,
                    "train_rows": len(train),
                    "validation_rows": len(validation),
                    "holdout_start": str(origin.date()),
                    "horizon": horizon,
                    "strategy": "recursive",
                },
                score,
            )
            logger.info("Trained %s WAPE=%s MAE=%s", backend, score.get("wape"), score.get("mae"))
        except Exception as exc:
            if backend == "lightgbm":
                raise ModelTrainingError(f"LightGBM training failed: {exc}") from exc
            errors[backend] = str(exc)
            logger.warning("Skipping %s: %s", backend, exc)

    ml_metrics = {name: values for name, values in metrics.items() if name in trained and _finite(values.get("wape"))}
    if not ml_metrics:
        raise ModelTrainingError("No machine-learning model produced a finite WAPE")
    selected = min(ml_metrics, key=lambda name: ml_metrics[name]["wape"])
    selected_model = trained[selected]
    model_path = settings.resolve("models") / f"{selected}.joblib"
    selection = {
        "model_name": selected,
        "model_version": selected_model.model_version,
        "path": str(model_path),
        "residual_std": selected_model.residual_std,
        "selection_metric": "wape",
    }
    (settings.resolve("models") / "selected_model.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")

    backtest = pd.concat(prediction_frames, ignore_index=True)
    backtest_path = settings.resolve("metrics") / "backtest_predictions.parquet"
    backtest_path.parent.mkdir(parents=True, exist_ok=True)
    backtest.to_parquet(backtest_path, index=False)

    baseline_best = min(
        (name for name in ("naive", "seasonal_naive", "moving_average") if _finite(metrics.get(name, {}).get("wape"))),
        key=lambda name: metrics[name]["wape"],
        default=None,
    )
    report = {
        "data_source": settings.data_source,
        "profile": settings.profile_name,
        "strategy": "recursive",
        "horizon_days": horizon,
        "holdout_start": str(origin.date()),
        "holdout_end": str(pd.Timestamp(split["max_date"]).date()),
        "validation_start": str(pd.Timestamp(split["validation_start"]).date()),
        "n_train_rows": int(len(train)),
        "n_validation_rows": int(len(validation)),
        "n_series": int(panel.groupby(["item_id", "store_id"]).ngroups),
        "models": metrics,
        "selected_model": selected,
        "selected_model_version": selected_model.model_version,
        "model_errors": errors,
        "best_baseline": baseline_best,
        "baseline_wape_lower_than_selected": bool(
            baseline_best is not None and metrics[baseline_best]["wape"] < metrics[selected]["wape"]
        ),
        "interval_method": "one-step validation residual standard deviation multiplied by sqrt(horizon day)",
        "notes": [
            "Holdout metrics use recursive forecasts from a single origin at the start of the last horizon window.",
            "The model is fit only on dates before the validation window. Validation is used for early stopping.",
            "Test actuals are not used as recursive inputs.",
            "These figures describe the configured local sample or the supplied extract. They are not a Kaggle M5 leaderboard score.",
        ],
    }
    _write_json(settings.resolve("metrics") / "evaluation.json", report)
    logger.info("Selected model %s", selected)
    return report


def run_forecast(settings: Settings) -> dict[str, Any]:
    """Write the operational 28-day forecast from the day after the last actual sale."""
    selection_path = settings.resolve("models") / "selected_model.json"
    if not selection_path.exists():
        raise DataNotAvailableError("No selected model is available. Run `python -m src.cli train` first.")
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    model = DemandForecaster.load(selection["path"])
    panel = load_model_panel(settings)
    future = build_forward_covariates(panel, settings.forecast_horizon)
    details = recursive_forecast(model, panel, future)
    forecasts = attach_forecast_ids(prediction_frame(details))
    forecasts["forecast_date"] = pd.to_datetime(forecasts["forecast_date"])
    warehouses = pd.read_parquet(settings.resolve("silver") / "warehouses.parquet")
    forecasts = forecasts.merge(warehouses[["store_id", "warehouse_id"]], on="store_id", how="left")
    gold_path = settings.resolve("gold") / "forecasts.parquet"
    artifact_path = settings.resolve("forecasts") / "forecast_28d.parquet"
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    forecasts.to_parquet(gold_path, index=False)
    forecasts.to_parquet(artifact_path, index=False)
    summary = summarise_prediction_run(forecasts)
    summary["path"] = str(gold_path)
    _write_json(settings.resolve("forecasts") / "forecast_summary.json", summary)
    logger.info("Forward forecast rows=%s model=%s", summary.get("rows"), summary.get("model_name"))
    return summary


def load_model_panel(settings: Settings) -> pd.DataFrame:
    """Load the daily sales panel, capped to the active profile."""
    path = settings.resolve("gold") / "daily_sales.parquet"
    if not path.exists():
        raise DataNotAvailableError(f"daily_sales is missing at {path}. Run the gold pipeline first.")
    daily = pd.read_parquet(path)
    daily["date"] = pd.to_datetime(daily["date"]).dt.normalize()
    counts = (
        daily.groupby(["item_id", "store_id"], sort=True)
        .size()
        .rename("n_days")
        .reset_index()
    )
    n_days = int(counts["n_days"].max()) if not counts.empty else 1
    row_cap = max(1, int(settings.profile.train_max_rows) // max(n_days, 1))
    keep_n = min(int(settings.profile.max_series), row_cap, len(counts))
    keep = counts.head(keep_n)[["item_id", "store_id"]]
    panel = daily.merge(keep, on=["item_id", "store_id"], how="inner")
    if panel.empty:
        raise ModelTrainingError("The modelling panel is empty after applying the profile limits")
    return panel.sort_values(["item_id", "store_id", "date"]).reset_index(drop=True)


def time_split(frame: pd.DataFrame, horizon: int) -> dict[str, Any]:
    """Split a panel into train, validation and test by date. Rows are not shuffled."""
    if horizon < 1:
        raise ModelTrainingError("Forecast horizon must be at least 1 day")
    dates = pd.to_datetime(frame["date"]).dt.normalize()
    max_date = pd.Timestamp(dates.max())
    test_start = max_date - pd.Timedelta(days=horizon - 1)
    validation_start = test_start - pd.Timedelta(days=horizon)
    if validation_start <= dates.min():
        raise ModelTrainingError("Not enough history for a train, validation and test split")
    return {
        "train": frame.loc[dates < validation_start].copy(),
        "validation": frame.loc[(dates >= validation_start) & (dates < test_start)].copy(),
        "test": frame.loc[dates >= test_start].copy(),
        "validation_start": validation_start,
        "test_start": test_start,
        "max_date": max_date,
    }


def _finite(value: object) -> bool:
    try:
        return math.isfinite(float(value))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return False


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_ready(payload), indent=2), encoding="utf-8")


def _json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    return value
