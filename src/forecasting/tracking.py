"""Experiment tracking with MLflow when it imports, and a JSON ledger either way."""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from typing import Any

from src.common.config import Settings
from src.common.logging import get_logger

logger = get_logger(__name__)


def log_experiment(settings: Settings, params: dict[str, Any], metrics: dict[str, Any]) -> dict[str, Any]:
    """Append an experiment record. MLflow failure does not fail training."""
    record: dict[str, Any] = {
        "logged_at": datetime.now(timezone.utc).isoformat(),
        "params": {key: _plain(value) for key, value in params.items()},
        "metrics": {key: _plain(value) for key, value in metrics.items()},
        "mlflow_status": "not_attempted",
        "mlflow_run_id": None,
    }
    try:
        import mlflow

        tracking_dir = settings.resolve("artifacts") / "mlruns"
        tracking_dir.mkdir(parents=True, exist_ok=True)
        mlflow.set_tracking_uri(tracking_dir.resolve().as_uri())
        mlflow.set_experiment("demand-forecasting")
        with mlflow.start_run(run_name=str(params.get("model_name", "model"))):
            mlflow.log_params({key: _param(value) for key, value in params.items()})
            numeric_metrics = {
                key: float(value)
                for key, value in metrics.items()
                if _is_finite_number(value)
            }
            if numeric_metrics:
                mlflow.log_metrics(numeric_metrics)
            active = mlflow.active_run()
            record["mlflow_run_id"] = None if active is None else active.info.run_id
            record["mlflow_status"] = "logged"
    except Exception as exc:
        record["mlflow_status"] = f"unavailable: {exc}"
        logger.warning("MLflow logging was not completed: %s", exc)

    ledger_path = settings.resolve("metrics") / "experiments.json"
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    existing: list[dict[str, Any]] = []
    if ledger_path.exists():
        existing = json.loads(ledger_path.read_text(encoding="utf-8"))
    existing.append(record)
    ledger_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    return record


def _param(value: Any) -> str | int | float:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return value
    return str(value)


def _plain(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _is_finite_number(value: Any) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False
