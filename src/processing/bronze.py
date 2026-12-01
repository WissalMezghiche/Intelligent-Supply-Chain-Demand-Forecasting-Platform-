"""Bronze layer: preserve source files as Parquet with ingestion metadata."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.common.config import Settings
from src.common.exceptions import DataIngestionError
from src.common.logging import get_logger

logger = get_logger(__name__)

RAW_TABLES = ("sales", "calendar", "prices")
SYNTHETIC_TABLES = (
    "products",
    "warehouses",
    "suppliers",
    "inventory",
    "purchase_orders",
    "product_suppliers",
)


def source_files(settings: Settings) -> dict[str, Path]:
    """Resolve the CSV inputs for the active data source."""
    if settings.data_source == "m5":
        raw_dir = settings.project_root / "data" / "raw" / "prepared"
    else:
        raw_dir = settings.resolve("raw_sample")
    synthetic_dir = settings.resolve("synthetic")
    files = {name: raw_dir / f"{name}.csv" for name in RAW_TABLES}
    files.update({name: synthetic_dir / f"{name}.csv" for name in SYNTHETIC_TABLES})
    return files


def run_bronze(settings: Settings, force: bool = False) -> dict[str, Any]:
    """Ingest source CSVs into data/bronze as Parquet."""
    settings.ensure_directories()
    bronze_dir = settings.resolve("bronze")
    manifest_path = bronze_dir / "_manifest.json"
    manifest = _read_manifest(manifest_path)
    report: dict[str, Any] = {}
    for name, path in source_files(settings).items():
        if not path.exists():
            raise DataIngestionError(
                f"Source file for '{name}' was not found at {path}. "
                "Run `python -m src.cli generate` for sample data, or `python -m src.cli ingest-m5` "
                "after placing the official M5 files in data/raw/m5/."
            )
        signature = f"{path.stat().st_size}:{path.stat().st_mtime_ns}"
        output = bronze_dir / f"{name}.parquet"
        previous = manifest.get(name, {})
        if not force and previous.get("signature") == signature and output.exists():
            logger.info("Bronze skip %s rows=%s", name, previous.get("rows"))
            report[name] = {"skipped": True, "rows": previous.get("rows"), "path": str(output)}
            continue
        frame = read_csv(path)
        frame["source_name"] = path.name
        frame["source_path"] = str(path)
        frame["ingestion_timestamp"] = pd.Timestamp.utcnow().isoformat()
        frame.to_parquet(output, index=False)
        manifest[name] = {"signature": signature, "rows": int(len(frame)), "source": str(path)}
        report[name] = {"skipped": False, "rows": int(len(frame)), "path": str(output)}
        logger.info("Bronze wrote %s rows=%s path=%s", name, len(frame), output)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    log_path = settings.resolve("reports") / "ingestion_log.json"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def read_csv(path: Path) -> pd.DataFrame:
    """Read a CSV with Polars, falling back to pandas if parsing fails."""
    try:
        import polars as pl

        frame = pl.read_csv(path, try_parse_dates=True, infer_schema_length=10000).to_pandas()
        logger.info("Read %s with Polars rows=%s", path.name, len(frame))
        return frame
    except Exception as exc:
        logger.warning("Polars could not read %s (%s). Falling back to pandas.", path, exc)
        return pd.read_csv(path)


def _read_manifest(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))
