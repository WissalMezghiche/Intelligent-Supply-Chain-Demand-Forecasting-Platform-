"""Gold layer analytical tables built with DuckDB SQL."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb

from src.common.config import Settings
from src.common.exceptions import DataValidationError
from src.common.logging import get_logger

logger = get_logger(__name__)

SQL_DIR = Path(__file__).resolve().parent / "sql"
REGISTERED = (
    "sales",
    "calendar",
    "prices",
    "products",
    "warehouses",
    "suppliers",
    "inventory",
    "purchase_orders",
)
GOLD_STEPS = (
    ("daily_sales", "daily_sales.sql", ("sales", "calendar", "prices")),
    ("product_demand_history", "product_demand_history.sql", ("daily_sales",)),
    ("warehouse_inventory_summary", "warehouse_inventory_summary.sql", ("inventory", "warehouses", "products")),
    ("supplier_performance", "supplier_performance.sql", ("purchase_orders", "suppliers")),
)


def run_gold(settings: Settings) -> dict[str, Any]:
    """Execute the reusable SQL transformations and write Gold Parquet tables."""
    settings.ensure_directories()
    silver = settings.resolve("silver")
    gold = settings.resolve("gold")
    for name in REGISTERED:
        path = silver / f"{name}.parquet"
        if not path.exists():
            raise DataValidationError(f"Silver table '{name}' is missing at {path}")
    report: dict[str, Any] = {}
    con = duckdb.connect()
    try:
        for name in REGISTERED:
            _register(con, name, silver / f"{name}.parquet")
        for output_name, sql_file, _depends in GOLD_STEPS:
            if output_name == "daily_sales":
                pass
            sql = (SQL_DIR / sql_file).read_text(encoding="utf-8")
            destination = gold / f"{output_name}.parquet"
            destination_sql = str(destination).replace("\\", "/").replace("'", "''")
            con.execute(f"COPY ({sql}) TO '{destination_sql}' (FORMAT PARQUET)")
            rows = con.execute("SELECT COUNT(*) FROM read_parquet(?)", [str(destination)]).fetchone()
            count = int(rows[0]) if rows else 0
            if count == 0:
                raise DataValidationError(f"Gold table '{output_name}' was written with zero rows")
            report[output_name] = {"rows": count, "path": str(destination), "sql": sql_file}
            if output_name == "daily_sales":
                _register(con, "daily_sales", destination)
            logger.info("Gold wrote %s rows=%s", output_name, count)
    finally:
        con.close()
    return report


def _register(connection: duckdb.DuckDBPyConnection, name: str, path: Path) -> None:
    if not name.replace("_", "").isalnum():
        raise DataValidationError(f"Unsafe SQL view name: {name}")
    literal = str(path).replace("\\", "/").replace("'", "''")
    connection.execute(f"CREATE OR REPLACE VIEW {name} AS SELECT * FROM read_parquet('{literal}')")
