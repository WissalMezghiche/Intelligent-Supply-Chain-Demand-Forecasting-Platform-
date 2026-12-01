"""Orchestrate the local sample or M5 pipeline."""

from __future__ import annotations

from typing import Any

from src.analysis.eda import run_eda
from src.common.config import Settings
from src.common.logging import configure_logging, get_logger
from src.forecasting.training import run_features, run_forecast, run_training
from src.ingestion.m5_loader import ingest_m5
from src.ingestion.retail_loader import ingest_uci
from src.ingestion.synthetic_generator import generate_sample_dataset
from src.inventory.engine import run_inventory
from src.optimization.scenarios import run_optimization
from src.processing.bronze import run_bronze
from src.processing.gold import run_gold
from src.processing.silver import run_silver
from src.suppliers.analytics import run_supplier_analytics

logger = get_logger(__name__)


def run_all(settings: Settings, force: bool = False) -> dict[str, Any]:
    """Run every default stage. Raises if a required stage fails."""
    configure_logging(settings)
    settings.ensure_directories()
    logger.info(
        "Pipeline start profile=%s source=%s seed=%s",
        settings.profile_name,
        settings.data_source,
        settings.random_seed,
    )
    report: dict[str, Any] = {}
    if settings.data_source == "sample":
        report["generate"] = generate_sample_dataset(settings)
    else:
        report["ingest_m5"] = ingest_m5(settings, settings.profile.max_series)
    report["uci"] = ingest_uci(settings)
    report["bronze"] = run_bronze(settings, force=force or settings.data_source == "sample")
    report["silver"] = run_silver(settings)
    report["gold"] = run_gold(settings)
    report["features"] = run_features(settings)
    report["training"] = run_training(settings)
    report["forecast"] = run_forecast(settings)
    report["inventory"] = run_inventory(settings)
    report["optimization"] = {
        key: value
        for key, value in run_optimization(settings, save=True).items()
        if key != "recommendation_rows"
    }
    report["suppliers"] = run_supplier_analytics(settings)
    report["eda"] = run_eda(settings)
    logger.info("Pipeline complete")
    return report
