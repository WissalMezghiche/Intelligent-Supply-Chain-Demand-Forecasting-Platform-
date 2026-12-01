"""Optional PySpark job.

This module is not imported by the local pipeline. Install PySpark separately,
then run:

    .\\.venv\\Scripts\\python.exe -m pipelines.spark.m5_spark_job data\\raw\\sample\\sales.csv artifacts\\reports\\spark_daily

The local DuckDB gold job remains the supported path on a laptop.
"""

from __future__ import annotations

import argparse
from pathlib import Path


def spark_available() -> bool:
    try:
        import pyspark  # noqa: F401
    except ImportError:
        return False
    return True


def run(sales_csv: Path, output_dir: Path) -> None:
    """Aggregate daily sales with Spark and write Parquet."""
    if not spark_available():
        raise ImportError(
            "PySpark is not installed. Install it from requirements-optional.txt "
            "in a separate environment. The default pipeline uses DuckDB and does not need Spark."
        )
    from pyspark.sql import SparkSession
    from pyspark.sql import functions as F

    spark = SparkSession.builder.appName("helios-supply-chain").master("local[*]").getOrCreate()
    try:
        sales = spark.read.option("header", True).option("inferSchema", True).csv(str(sales_csv))
        daily = sales.groupBy("date").agg(F.sum("sales").alias("sales_volume"))
        output_dir.mkdir(parents=True, exist_ok=True)
        daily.write.mode("overwrite").parquet(str(output_dir))
    finally:
        spark.stop()


def main() -> None:
    parser = argparse.ArgumentParser(description="Optional Spark aggregation")
    parser.add_argument("sales_csv")
    parser.add_argument("output_dir")
    args = parser.parse_args()
    run(Path(args.sales_csv), Path(args.output_dir))


if __name__ == "__main__":
    main()
