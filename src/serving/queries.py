"""Read Gold and artifact tables for the API, dashboard and copilot.

Queries are fixed. User text is never interpolated into SQL.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from src.common.config import Settings
from src.common.exceptions import DataNotAvailableError


class PlatformData:
    """Small analytical reader over the local Parquet outputs."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def health(self) -> dict[str, Any]:
        gold = self.settings.resolve("gold")
        return {
            "status": "ok",
            "profile": self.settings.profile_name,
            "data_source": self.settings.data_source,
            "data_ready": (gold / "daily_sales.parquet").exists(),
            "forecast_ready": (gold / "forecasts.parquet").exists(),
            "inventory_ready": (gold / "inventory_position.parquet").exists(),
            "model_ready": (self.settings.resolve("models") / "selected_model.json").exists(),
        }

    def products(self, search: str | None = None, limit: int = 100, offset: int = 0) -> pd.DataFrame:
        frame = self._read("silver", "products")
        if search:
            text = search.lower()
            mask = frame["product_name"].astype(str).str.lower().str.contains(text, regex=False) | frame[
                "product_id"
            ].astype(str).str.lower().str.contains(text, regex=False)
            frame = frame.loc[mask]
        return frame.sort_values("product_id").iloc[offset : offset + limit]

    def warehouses(self) -> pd.DataFrame:
        return self._read("silver", "warehouses").sort_values("warehouse_id")

    def sales_summary(self) -> dict[str, Any]:
        daily = self._read("gold", "daily_sales")
        products = self._read("silver", "products")
        warehouses = self._read("silver", "warehouses")
        inventory = self._optional("gold", "inventory_position")
        metrics = self._optional_json(self.settings.resolve("metrics") / "evaluation.json")
        optimization = self._optional_json(self.settings.resolve("reports") / "optimization.json")
        selected = None
        if metrics and metrics.get("selected_model"):
            selected = metrics["models"].get(metrics["selected_model"], {})
        risk_count = 0
        inventory_value = None
        if inventory is not None and not inventory.empty:
            risk_count = int(inventory["risk_level"].isin(["HIGH", "CRITICAL"]).sum())
            inventory_value = float((inventory["current_stock"] * inventory["unit_cost"]).sum())
        return {
            "total_revenue": float(daily["revenue"].fillna(0).sum()),
            "total_sales_volume": float(daily["sales"].sum()),
            "total_inventory_value": inventory_value,
            "product_count": int(products["product_id"].nunique()),
            "warehouse_count": int(warehouses["warehouse_id"].nunique()),
            "products_at_risk": risk_count,
            "forecast_wape": None if not selected else selected.get("wape"),
            "forecast_accuracy": None if not selected or selected.get("wape") is None else 1 - float(selected["wape"]),
            "selected_model": None if not metrics else metrics.get("selected_model"),
            "estimated_operational_cost": None if not optimization else optimization.get("total_operational_cost"),
            "currency": self.settings.currency,
            "history_start": str(pd.Timestamp(daily["date"].min()).date()),
            "history_end": str(pd.Timestamp(daily["date"].max()).date()),
            "data_source": self.settings.data_source,
            "sources": ["data/gold/daily_sales.parquet", "data/gold/inventory_position.parquet"],
        }

    def sales_trend(self) -> pd.DataFrame:
        path = self._require("gold", "daily_sales")
        frame = self._query(
            """
            SELECT CAST(date AS DATE) AS date,
                   SUM(sales) AS sales_volume,
                   SUM(revenue) AS revenue
            FROM read_parquet(?)
            GROUP BY 1
            ORDER BY 1
            """,
            [str(path)],
        )
        return frame

    def category_performance(self) -> pd.DataFrame:
        path = self._require("gold", "daily_sales")
        return self._query(
            """
            SELECT cat_id AS category,
                   SUM(sales) AS sales_volume,
                   SUM(revenue) AS revenue
            FROM read_parquet(?)
            GROUP BY 1
            ORDER BY revenue DESC
            """,
            [str(path)],
        )

    def forecasts(
        self,
        product_id: str | None = None,
        store_id: str | None = None,
        limit: int = 500,
    ) -> pd.DataFrame:
        frame = self._read("gold", "forecasts")
        if product_id:
            frame = frame.loc[frame["product_id"].astype(str) == product_id]
        if store_id:
            frame = frame.loc[frame["store_id"].astype(str) == store_id]
        if product_id and frame.empty:
            raise DataNotAvailableError(f"No forecast was found for product_id '{product_id}'")
        return frame.sort_values(["product_id", "store_id", "forecast_date"]).head(limit)

    def inventory_positions(self, risk_level: str | None = None, warehouse_id: str | None = None, category: str | None = None) -> pd.DataFrame:
        frame = self._read("gold", "inventory_position")
        if risk_level:
            frame = frame.loc[frame["risk_level"].astype(str).str.upper() == risk_level.upper()]
        if warehouse_id:
            frame = frame.loc[frame["warehouse_id"].astype(str) == warehouse_id]
        if category:
            frame = frame.loc[frame["category"].astype(str).str.upper() == category.upper()]
        rank = {"CRITICAL": 0, "HIGH": 1, "MEDIUM": 2, "LOW": 3}
        frame = frame.assign(_risk_rank=frame["risk_level"].map(rank).fillna(9))
        return frame.sort_values(["_risk_rank", "days_of_inventory"], ascending=[True, True]).drop(columns="_risk_rank")

    def recommendations(self, limit: int = 500) -> pd.DataFrame:
        return self._read("gold", "recommendations").head(limit)

    def supplier_performance(self) -> pd.DataFrame:
        path = self.settings.resolve("gold") / "supplier_risk.parquet"
        if path.exists():
            return pd.read_parquet(path).sort_values("supplier_risk_score", ascending=False)
        return self._read("gold", "supplier_performance")

    def model_metrics(self) -> dict[str, Any]:
        path = self.settings.resolve("metrics") / "evaluation.json"
        if not path.exists():
            raise DataNotAvailableError("Model metrics are not available. Run `python -m src.cli train` first.")
        return json.loads(path.read_text(encoding="utf-8"))

    def experiments(self) -> list[dict[str, Any]]:
        path = self.settings.resolve("metrics") / "experiments.json"
        if not path.exists():
            return []
        return json.loads(path.read_text(encoding="utf-8"))

    def backtest(self, product_id: str | None = None, store_id: str | None = None, model_name: str | None = None) -> pd.DataFrame:
        path = self.settings.resolve("metrics") / "backtest_predictions.parquet"
        if not path.exists():
            raise DataNotAvailableError("Backtest predictions are not available. Train a model first.")
        frame = pd.read_parquet(path)
        if product_id:
            frame = frame.loc[frame["item_id"].astype(str) == product_id]
        if store_id:
            frame = frame.loc[frame["store_id"].astype(str) == store_id]
        if model_name:
            frame = frame.loc[frame["model_name"].astype(str) == model_name]
        return frame.sort_values(["model_name", "date"])

    def product_history(self, product_id: str, store_id: str | None = None) -> pd.DataFrame:
        frame = self._read("gold", "daily_sales")
        frame = frame.loc[frame["item_id"].astype(str) == product_id]
        if store_id:
            frame = frame.loc[frame["store_id"].astype(str) == store_id]
        return frame.sort_values("date")

    def _read(self, layer: str, name: str) -> pd.DataFrame:
        return pd.read_parquet(self._require(layer, name))

    def _optional(self, layer: str, name: str) -> pd.DataFrame | None:
        path = self.settings.resolve(layer) / f"{name}.parquet"
        if not path.exists():
            return None
        return pd.read_parquet(path)

    def _require(self, layer: str, name: str) -> Path:
        path = self.settings.resolve(layer) / f"{name}.parquet"
        if not path.exists():
            raise DataNotAvailableError(
                f"Dataset '{name}' was not found at {path}. Run `python -m src.cli all` to build it."
            )
        return path

    def _query(self, sql: str, params: list[Any]) -> pd.DataFrame:
        connection = duckdb.connect()
        try:
            return connection.execute(sql, params).df()
        finally:
            connection.close()

    @staticmethod
    def _optional_json(path: Path) -> dict[str, Any] | None:
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))
