"""Exploratory summaries and Plotly charts saved under artifacts/reports/eda."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd
import plotly.express as px

from src.common.config import Settings
from src.common.exceptions import DataNotAvailableError
from src.common.logging import get_logger

logger = get_logger(__name__)


def run_eda(settings: Settings) -> dict[str, Any]:
    """Summarise gold daily sales and write interactive HTML charts."""
    path = settings.resolve("gold") / "daily_sales.parquet"
    if not path.exists():
        raise DataNotAvailableError(f"daily_sales is missing at {path}")
    sales = pd.read_parquet(path)
    sales["date"] = pd.to_datetime(sales["date"])
    output = settings.resolve("reports") / "eda"
    output.mkdir(parents=True, exist_ok=True)
    summary = build_summary(sales)
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _charts(sales, output)
    logger.info("EDA summary written to %s", output)
    return {"path": str(output), "total_sales_volume": summary["total_sales_volume"]}


def build_summary(sales: pd.DataFrame) -> dict[str, Any]:
    """Aggregate the exploratory measures used by the notebook and the report."""
    frame = sales.copy()
    frame["date"] = pd.to_datetime(frame["date"])
    frame["revenue"] = frame["revenue"].fillna(0)
    daily = frame.groupby("date", as_index=False)["sales"].sum()
    weekday = frame.groupby(frame["date"].dt.dayofweek)["sales"].mean()
    weekend = float(weekday.loc[weekday.index >= 5].mean()) if (weekday.index >= 5).any() else 0.0
    weekdays = float(weekday.loc[weekday.index < 5].mean()) if (weekday.index < 5).any() else 0.0
    product = frame.groupby("item_id")["sales"].sum().sort_values(ascending=False)
    return {
        "total_sales_volume": float(frame["sales"].sum()),
        "total_revenue": float(frame["revenue"].sum()),
        "history_start": str(frame["date"].min().date()),
        "history_end": str(frame["date"].max().date()),
        "average_daily_sales": float(daily["sales"].mean()),
        "weekday_average_demand": weekdays,
        "weekend_average_demand": weekend,
        "top_products": [{"item_id": item, "sales": float(value)} for item, value in product.head(10).items()],
        "low_demand_products": [{"item_id": item, "sales": float(value)} for item, value in product.tail(10).items()],
        "category_sales": {str(key): float(value) for key, value in frame.groupby("cat_id")["sales"].sum().items()},
        "store_sales": {str(key): float(value) for key, value in frame.groupby("store_id")["sales"].sum().items()},
    }


def _charts(sales: pd.DataFrame, output) -> None:
    daily = sales.groupby("date", as_index=False).agg(sales=("sales", "sum"), revenue=("revenue", "sum"))
    px.line(daily, x="date", y="sales", title="Daily sales volume").write_html(output / "daily_sales.html")
    monthly = daily.copy()
    monthly["month"] = monthly["date"].dt.to_period("M").astype(str)
    by_month = monthly.groupby("month", as_index=False)["sales"].sum()
    px.bar(by_month, x="month", y="sales", title="Monthly sales volume").write_html(output / "monthly_sales.html")
    by_category = sales.groupby("cat_id", as_index=False)["sales"].sum()
    px.bar(by_category, x="cat_id", y="sales", title="Sales by category").write_html(output / "category_sales.html")
    by_store = sales.groupby("store_id", as_index=False)["sales"].sum()
    px.bar(by_store, x="store_id", y="sales", title="Sales by store").write_html(output / "store_sales.html")
    sales = sales.copy()
    sales["weekend"] = sales["date"].dt.dayofweek >= 5
    weekend = sales.groupby("weekend", as_index=False)["sales"].mean()
    weekend["period"] = weekend["weekend"].map({False: "Weekday", True: "Weekend"})
    px.bar(weekend, x="period", y="sales", title="Average demand on weekdays and weekends").write_html(
        output / "weekend_sales.html"
    )
