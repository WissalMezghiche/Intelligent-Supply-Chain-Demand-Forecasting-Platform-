"""Command line entry point.

Examples (PowerShell, from the repository root):

    .\\.venv\\Scripts\\python.exe -m src.cli all
    .\\.venv\\Scripts\\python.exe -m src.cli generate
    .\\.venv\\Scripts\\python.exe -m src.cli ingest-m5
"""

from __future__ import annotations

import argparse
import json
from typing import Any

from src.common.config import load_settings
from src.common.logging import configure_logging, get_logger
from src.forecasting.training import run_features, run_forecast, run_training
from src.ingestion.m5_loader import ingest_m5
from src.ingestion.retail_loader import ingest_uci
from src.ingestion.synthetic_generator import generate_sample_dataset
from src.inventory.engine import run_inventory
from src.optimization.scenarios import run_optimization
from src.pipeline import run_all
from src.processing.bronze import run_bronze
from src.processing.gold import run_gold
from src.processing.silver import run_silver
from src.suppliers.analytics import run_supplier_analytics
from src.analysis.eda import run_eda

logger = get_logger(__name__)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Intelligent Supply Chain & Demand Forecasting Platform")
    parser.add_argument("--profile", default=None, help="local_small, local_standard or scalable")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in (
        "all",
        "generate",
        "ingest-m5",
        "ingest-uci",
        "bronze",
        "silver",
        "gold",
        "features",
        "train",
        "forecast",
        "inventory",
        "optimize",
        "suppliers",
        "eda",
    ):
        command = sub.add_parser(name)
        if name in {"all", "bronze"}:
            command.add_argument("--force", action="store_true")
        if name == "ingest-m5":
            command.add_argument("--max-series", type=int, default=None)
    args = parser.parse_args(argv)
    settings = load_settings(profile=args.profile)
    configure_logging(settings)
    settings.ensure_directories()
    try:
        result = _execute(args.command, settings, args)
    except Exception as exc:
        logger.exception("Command %s failed", args.command)
        print(f"ERROR: {exc}")
        return 1
    print(json.dumps(_brief(result), indent=2, default=str))
    return 0


def _execute(command: str, settings: Any, args: Any) -> Any:
    if command == "all":
        return run_all(settings, force=args.force)
    if command == "generate":
        return generate_sample_dataset(settings)
    if command == "ingest-m5":
        return ingest_m5(settings, args.max_series)
    if command == "ingest-uci":
        return ingest_uci(settings)
    if command == "bronze":
        return run_bronze(settings, force=args.force)
    if command == "silver":
        return run_silver(settings)
    if command == "gold":
        return run_gold(settings)
    if command == "features":
        return run_features(settings)
    if command == "train":
        return run_training(settings)
    if command == "forecast":
        return run_forecast(settings)
    if command == "inventory":
        return run_inventory(settings)
    if command == "optimize":
        result = run_optimization(settings, save=True)
        result.pop("recommendation_rows", None)
        return result
    if command == "suppliers":
        return run_supplier_analytics(settings)
    if command == "eda":
        return run_eda(settings)
    raise ValueError(f"Unknown command {command}")


def _brief(result: Any) -> Any:
    if isinstance(result, dict):
        return {key: _brief(value) for key, value in result.items() if key != "recommendation_rows"}
    return result


if __name__ == "__main__":
    raise SystemExit(main())
