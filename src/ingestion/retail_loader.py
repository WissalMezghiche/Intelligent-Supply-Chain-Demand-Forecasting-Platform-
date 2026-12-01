"""Optional loader for the UCI Online Retail II dataset.

The dataset is not mixed into the demand-forecasting model. Its grain is a
customer invoice line, which is a different business context from the daily
product-store panel. When a file is present, this module writes a transaction
extract that the exploratory report can summarize separately.

Source: https://archive.ics.uci.edu/dataset/502/online+retail+ii
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from src.common.config import Settings
from src.common.exceptions import DataIngestionError
from src.common.logging import get_logger

logger = get_logger(__name__)

CANDIDATE_NAMES = (
    "online_retail_II.csv",
    "online_retail_ii.csv",
    "online_retail_II.xlsx",
    "online_retail_ii.xlsx",
)


def ingest_uci(settings: Settings, max_rows: int | None = None) -> dict[str, Any]:
    """Load UCI Online Retail II when a local file exists. Skip cleanly otherwise."""
    raw_dir = settings.resolve("raw_uci")
    raw_dir.mkdir(parents=True, exist_ok=True)
    path = _find_file(raw_dir)
    if path is None:
        logger.info("UCI Online Retail II file not found in %s. Skipping.", raw_dir)
        return {"status": "skipped", "reason": f"No UCI file in {raw_dir}"}

    frame = _read(path)
    column_map = {column: str(column).strip().lower().replace(" ", "_") for column in frame.columns}
    frame = frame.rename(columns=column_map)
    required = {"invoice", "stockcode", "quantity", "invoicedate", "price"}
    # UCI uses Invoice, StockCode, Description, Quantity, InvoiceDate, Price, Customer ID, Country
    aliases = {
        "invoice": ["invoice", "invoiceno", "invoice_no"],
        "stockcode": ["stockcode", "stock_code"],
        "quantity": ["quantity"],
        "invoicedate": ["invoicedate", "invoice_date"],
        "price": ["price", "unitprice", "unit_price"],
    }
    renamed = frame.copy()
    for target, options in aliases.items():
        for option in options:
            if option in renamed.columns:
                renamed = renamed.rename(columns={option: target})
                break
    missing = sorted(required - set(renamed.columns))
    if missing:
        raise DataIngestionError(f"UCI file {path.name} is missing columns: {missing}")

    renamed["invoicedate"] = pd.to_datetime(renamed["invoicedate"], errors="coerce")
    renamed["quantity"] = pd.to_numeric(renamed["quantity"], errors="coerce")
    renamed["price"] = pd.to_numeric(renamed["price"], errors="coerce")
    before = len(renamed)
    renamed = renamed.dropna(subset=["invoice", "stockcode", "invoicedate", "quantity", "price"])
    renamed = renamed[(renamed["quantity"] > 0) & (renamed["price"] > 0)]
    if max_rows is not None:
        renamed = renamed.head(max_rows)
    renamed["data_origin"] = "uci_online_retail_ii"
    output = settings.resolve("bronze") / "uci_transactions.parquet"
    output.parent.mkdir(parents=True, exist_ok=True)
    renamed.to_parquet(output, index=False)
    logger.info("UCI transactions rows_in=%s rows_out=%s path=%s", before, len(renamed), output)
    return {"status": "loaded", "rows_in": int(before), "rows_out": int(len(renamed)), "path": str(output)}


def _find_file(directory: Path) -> Path | None:
    for name in CANDIDATE_NAMES:
        candidate = directory / name
        if candidate.exists():
            return candidate
    matches = list(directory.glob("*.csv")) + list(directory.glob("*.xlsx"))
    return matches[0] if matches else None


def _read(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".csv":
        try:
            import polars as pl

            return pl.read_csv(path, infer_schema_length=10000).to_pandas()
        except Exception as exc:
            logger.warning("Polars could not read %s (%s). Using pandas.", path.name, exc)
            return pd.read_csv(path)
    try:
        return pd.read_excel(path)
    except ImportError as exc:
        raise DataIngestionError(
            "Reading the UCI Excel file requires openpyxl. "
            "Install it with `.\\.venv\\Scripts\\python.exe -m pip install openpyxl` "
            "or export the workbook to CSV."
        ) from exc
