"""Response and request models."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    profile: str
    data_source: str
    data_ready: bool
    forecast_ready: bool
    inventory_ready: bool
    model_ready: bool


class Product(BaseModel):
    product_id: str
    product_name: str
    category: str
    department: str
    unit_cost: float
    selling_price: float
    minimum_order_quantity: int
    active_status: bool


class Warehouse(BaseModel):
    warehouse_id: str
    warehouse_name: str
    country: str
    city: str
    capacity: float
    storage_cost_per_unit: float
    store_id: str


class SalesSummary(BaseModel):
    total_revenue: float
    total_sales_volume: float
    total_inventory_value: float | None
    product_count: int
    warehouse_count: int
    products_at_risk: int
    forecast_wape: float | None
    forecast_accuracy: float | None
    selected_model: str | None
    estimated_operational_cost: float | None
    currency: str
    history_start: str
    history_end: str
    data_source: str
    sources: list[str]


class OptimizeRequest(BaseModel):
    procurement_budget: float | None = Field(default=None, gt=0)
    lead_time_delta_days: int = 0
    stockout_penalty_per_unit: float | None = Field(default=None, ge=0)
    holding_cost_per_unit_day: float | None = Field(default=None, ge=0)
    save: bool = False


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)


class ChatResponse(BaseModel):
    answer: str
    intent: str
    mode: str
    sources: list[str]
    facts: list[dict[str, Any]]
    data_source: str
    can_modify_inventory: bool
