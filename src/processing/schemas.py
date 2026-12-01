"""Column specifications used by ingestion and silver validation."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ColumnSpec:
    name: str
    kind: str
    required: bool = True
    nullable: bool = True


TABLES: dict[str, tuple[ColumnSpec, ...]] = {
    "sales": (
        ColumnSpec("item_id", "string", nullable=False),
        ColumnSpec("dept_id", "string", nullable=False),
        ColumnSpec("cat_id", "string", nullable=False),
        ColumnSpec("store_id", "string", nullable=False),
        ColumnSpec("state_id", "string", nullable=True),
        ColumnSpec("date", "date", nullable=False),
        ColumnSpec("sales", "float", nullable=False),
        ColumnSpec("data_origin", "string", nullable=True),
    ),
    "calendar": (
        ColumnSpec("date", "date", nullable=False),
        ColumnSpec("weekday", "string", nullable=True),
        ColumnSpec("wday", "int", nullable=True),
        ColumnSpec("month", "int", nullable=True),
        ColumnSpec("year", "int", nullable=True),
        ColumnSpec("event_name", "string", nullable=True),
        ColumnSpec("event_type", "string", nullable=True),
    ),
    "prices": (
        ColumnSpec("item_id", "string", nullable=False),
        ColumnSpec("store_id", "string", nullable=False),
        ColumnSpec("date", "date", nullable=False),
        ColumnSpec("sell_price", "float", nullable=False),
    ),
    "products": (
        ColumnSpec("product_id", "string", nullable=False),
        ColumnSpec("product_name", "string", nullable=False),
        ColumnSpec("category", "string", nullable=False),
        ColumnSpec("department", "string", nullable=False),
        ColumnSpec("unit_cost", "float", nullable=False),
        ColumnSpec("selling_price", "float", nullable=False),
        ColumnSpec("minimum_order_quantity", "int", nullable=False),
        ColumnSpec("active_status", "bool", nullable=False),
    ),
    "warehouses": (
        ColumnSpec("warehouse_id", "string", nullable=False),
        ColumnSpec("warehouse_name", "string", nullable=False),
        ColumnSpec("country", "string", nullable=False),
        ColumnSpec("city", "string", nullable=False),
        ColumnSpec("capacity", "float", nullable=False),
        ColumnSpec("storage_cost_per_unit", "float", nullable=False),
        ColumnSpec("store_id", "string", nullable=False),
    ),
    "suppliers": (
        ColumnSpec("supplier_id", "string", nullable=False),
        ColumnSpec("supplier_name", "string", nullable=False),
        ColumnSpec("country", "string", nullable=False),
        ColumnSpec("average_lead_time_days", "float", nullable=False),
        ColumnSpec("reliability_score", "float", nullable=False),
        ColumnSpec("minimum_order_value", "float", nullable=False),
        ColumnSpec("capacity_units", "float", nullable=False),
    ),
    "inventory": (
        ColumnSpec("inventory_id", "string", nullable=False),
        ColumnSpec("product_id", "string", nullable=False),
        ColumnSpec("warehouse_id", "string", nullable=False),
        ColumnSpec("current_stock", "float", nullable=False),
        ColumnSpec("reserved_stock", "float", nullable=False),
        ColumnSpec("available_stock", "float", nullable=False),
        ColumnSpec("safety_stock", "float", nullable=True),
        ColumnSpec("last_updated", "date", nullable=False),
    ),
    "purchase_orders": (
        ColumnSpec("purchase_order_id", "string", nullable=False),
        ColumnSpec("supplier_id", "string", nullable=False),
        ColumnSpec("product_id", "string", nullable=False),
        ColumnSpec("warehouse_id", "string", nullable=False),
        ColumnSpec("order_quantity", "float", nullable=False),
        ColumnSpec("unit_cost", "float", nullable=False),
        ColumnSpec("order_date", "date", nullable=False),
        ColumnSpec("expected_delivery_date", "date", nullable=False),
        ColumnSpec("actual_delivery_date", "date", nullable=True),
        ColumnSpec("order_status", "string", nullable=False),
    ),
    "product_suppliers": (
        ColumnSpec("product_id", "string", nullable=False),
        ColumnSpec("supplier_id", "string", nullable=False),
        ColumnSpec("is_primary", "bool", nullable=False),
    ),
}

BUSINESS_KEYS: dict[str, tuple[str, ...]] = {
    "sales": ("item_id", "store_id", "date"),
    "calendar": ("date",),
    "prices": ("item_id", "store_id", "date"),
    "products": ("product_id",),
    "warehouses": ("warehouse_id",),
    "suppliers": ("supplier_id",),
    "inventory": ("product_id", "warehouse_id"),
    "purchase_orders": ("purchase_order_id",),
    "product_suppliers": ("product_id", "supplier_id"),
}
