"""Reproducible synthetic operational data and an M5-shaped sample demand history.

The fictional company is Helios Retail Europe. Every row written by this module is
simulated. Sample sales follow the M5 column ideas (item, department, category,
store, date, price) but they are not the Kaggle M5 dataset.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.common.config import Settings
from src.common.logging import get_logger

logger = get_logger(__name__)

EVENTS = (
    ("01-01", "New Year", "HOLIDAY", 1.35),
    ("02-14", "Valentine Promotion", "PROMOTION", 1.25),
    ("05-01", "Labour Day", "HOLIDAY", 1.15),
    ("07-15", "Summer Sale", "PROMOTION", 1.30),
    ("11-29", "Black Friday", "PROMOTION", 1.55),
    ("12-24", "Christmas Eve", "HOLIDAY", 1.45),
    ("12-26", "Boxing Week", "PROMOTION", 1.20),
)

STORES = (
    ("DE_BER_1", "WH_DE_BER", "Berlin Fulfilment Centre", "Germany", "Berlin", 80000, 0.015),
    ("FR_PAR_1", "WH_FR_PAR", "Paris Fulfilment Centre", "France", "Paris", 70000, 0.018),
    ("ES_MAD_1", "WH_ES_MAD", "Madrid Fulfilment Centre", "Spain", "Madrid", 60000, 0.014),
    ("IT_MIL_1", "WH_IT_MIL", "Milan Fulfilment Centre", "Italy", "Milan", 55000, 0.016),
    ("NL_AMS_1", "WH_NL_AMS", "Amsterdam Fulfilment Centre", "Netherlands", "Amsterdam", 65000, 0.017),
    ("PL_WAW_1", "WH_PL_WAW", "Warsaw Fulfilment Centre", "Poland", "Warsaw", 50000, 0.012),
    ("SE_STO_1", "WH_SE_STO", "Stockholm Fulfilment Centre", "Sweden", "Stockholm", 45000, 0.020),
    ("BE_BRU_1", "WH_BE_BRU", "Brussels Fulfilment Centre", "Belgium", "Brussels", 48000, 0.017),
    ("AT_VIE_1", "WH_AT_VIE", "Vienna Fulfilment Centre", "Austria", "Vienna", 42000, 0.016),
    ("PT_LIS_1", "WH_PT_LIS", "Lisbon Fulfilment Centre", "Portugal", "Lisbon", 40000, 0.013),
)

SUPPLIERS = (
    ("SUP_001", "Nordic Fresh Foods", "Denmark", 5, 0.96, 150.0, 20000),
    ("SUP_002", "Rhine Household Goods", "Germany", 7, 0.90, 200.0, 25000),
    ("SUP_003", "Loire Specialty Goods", "France", 9, 0.84, 250.0, 15000),
    ("SUP_004", "Vistula Trading", "Poland", 12, 0.78, 100.0, 30000),
    ("SUP_005", "Adriatic Components", "Italy", 14, 0.70, 300.0, 12000),
    ("SUP_006", "Iberian Pantry Co", "Spain", 8, 0.88, 180.0, 18000),
    ("SUP_007", "Baltic Paper Mills", "Estonia", 11, 0.82, 220.0, 22000),
    ("SUP_008", "Alpine Leisure Supply", "Austria", 10, 0.86, 160.0, 14000),
)

# Curated catalog. Costs and names are synthetic. The first profile.n_products rows are used.
PRODUCTS = (
    ("FOODS_1_001", "Organic Whole Milk 1L", "FOODS", "FOODS_1", 8.0, 18.0),
    ("FOODS_1_002", "Sourdough Loaf", "FOODS", "FOODS_1", 4.0, 12.0),
    ("FOODS_2_003", "Free Range Eggs 12pk", "FOODS", "FOODS_2", 6.0, 16.0),
    ("FOODS_1_004", "Arabica Coffee Beans 500g", "FOODS", "FOODS_1", 12.0, 28.0),
    ("FOODS_2_005", "Salted Butter 250g", "FOODS", "FOODS_2", 3.0, 9.0),
    ("FOODS_1_006", "Penne Pasta 500g", "FOODS", "FOODS_1", 2.0, 6.0),
    ("FOODS_1_007", "Extra Virgin Olive Oil 750ml", "FOODS", "FOODS_1", 10.0, 22.0),
    ("FOODS_2_008", "Greek Yogurt 500g", "FOODS", "FOODS_2", 3.5, 10.0),
    ("FOODS_2_009", "Smoked Salmon 200g", "FOODS", "FOODS_2", 14.0, 32.0),
    ("FOODS_3_010", "Orange Juice 1L", "FOODS", "FOODS_3", 3.0, 8.0),
    ("FOODS_2_011", "Cheddar Cheese 400g", "FOODS", "FOODS_2", 6.0, 14.0),
    ("FOODS_1_012", "Basmati Rice 1kg", "FOODS", "FOODS_1", 3.0, 8.0),
    ("FOODS_1_013", "Tomato Passata 700g", "FOODS", "FOODS_1", 1.5, 4.5),
    ("FOODS_1_014", "Dark Chocolate 70% 100g", "FOODS", "FOODS_1", 2.5, 7.0),
    ("FOODS_3_015", "Sparkling Water 6x1L", "FOODS", "FOODS_3", 4.0, 11.0),
    ("FOODS_2_016", "Chicken Breast 500g", "FOODS", "FOODS_2", 7.0, 16.0),
    ("HOUSEHOLD_1_017", "Laundry Detergent 2L", "HOUSEHOLD", "HOUSEHOLD_1", 6.0, 16.0),
    ("HOUSEHOLD_1_018", "Dishwasher Tablets 40pk", "HOUSEHOLD", "HOUSEHOLD_1", 8.0, 20.0),
    ("HOUSEHOLD_2_019", "Paper Towels 8pk", "HOUSEHOLD", "HOUSEHOLD_2", 5.0, 14.0),
    ("HOUSEHOLD_2_020", "Bathroom Tissue 12pk", "HOUSEHOLD", "HOUSEHOLD_2", 6.0, 15.0),
    ("HOUSEHOLD_1_021", "Hand Soap 300ml", "HOUSEHOLD", "HOUSEHOLD_1", 2.0, 6.0),
    ("HOUSEHOLD_1_022", "All-Purpose Cleaner 1L", "HOUSEHOLD", "HOUSEHOLD_1", 3.0, 8.0),
    ("HOUSEHOLD_2_023", "Bin Liners 40pk", "HOUSEHOLD", "HOUSEHOLD_2", 2.5, 7.0),
    ("HOUSEHOLD_2_024", "Aluminium Foil 30m", "HOUSEHOLD", "HOUSEHOLD_2", 2.0, 6.0),
    ("HOUSEHOLD_2_025", "Rechargeable Batteries AA 8pk", "HOUSEHOLD", "HOUSEHOLD_2", 8.0, 18.0),
    ("HOUSEHOLD_2_026", "LED Bulb 8W", "HOUSEHOLD", "HOUSEHOLD_2", 3.0, 9.0),
    ("HOUSEHOLD_2_027", "Cotton Towels 2pk", "HOUSEHOLD", "HOUSEHOLD_2", 10.0, 24.0),
    ("HOUSEHOLD_1_028", "Glass Cleaner 750ml", "HOUSEHOLD", "HOUSEHOLD_1", 2.5, 7.0),
    ("HOBBIES_1_029", "Ballpoint Pens 10pk", "HOBBIES", "HOBBIES_1", 2.0, 6.0),
    ("HOBBIES_1_030", "A4 Printer Paper 500 sheets", "HOBBIES", "HOBBIES_1", 5.0, 12.0),
    ("HOBBIES_2_031", "Puzzle 1000 pieces", "HOBBIES", "HOBBIES_2", 8.0, 20.0),
    ("HOBBIES_2_032", "Yoga Mat", "HOBBIES", "HOBBIES_2", 12.0, 30.0),
    ("HOBBIES_2_033", "Watercolour Set", "HOBBIES", "HOBBIES_2", 9.0, 22.0),
    ("HOBBIES_2_034", "Running Socks 3pk", "HOBBIES", "HOBBIES_2", 6.0, 16.0),
    ("HOBBIES_1_035", "Hardcover Notebook", "HOBBIES", "HOBBIES_1", 4.0, 12.0),
    ("HOBBIES_2_036", "Board Game Family", "HOBBIES", "HOBBIES_2", 18.0, 40.0),
    ("HOBBIES_2_037", "Acrylic Paint Set", "HOBBIES", "HOBBIES_2", 10.0, 24.0),
    ("HOBBIES_2_038", "Skipping Rope", "HOBBIES", "HOBBIES_2", 5.0, 14.0),
    ("HOBBIES_1_039", "Ceramic Mug", "HOBBIES", "HOBBIES_1", 4.0, 12.0),
    ("HOBBIES_2_040", "Desk Lamp", "HOBBIES", "HOBBIES_2", 15.0, 36.0),
)

CATEGORY_BASE = {"FOODS": 16.0, "HOUSEHOLD": 7.0, "HOBBIES": 3.5}
COVER_DAYS = np.array([3, 7, 12, 20, 35, 60, 100, 140])
COVER_PROBS = np.array([0.08, 0.12, 0.15, 0.20, 0.20, 0.12, 0.08, 0.05])


def generate_sample_dataset(settings: Settings) -> dict[str, Any]:
    """Create the sample demand history and the synthetic operational tables."""
    rng = np.random.default_rng(settings.random_seed)
    end = pd.Timestamp(settings.sample_end_date)
    dates = pd.date_range(end - pd.Timedelta(days=settings.profile.n_days - 1), end, freq="D")
    products = _product_frame(settings, rng)
    stores = _store_frame(settings)
    suppliers = _supplier_frame(settings, rng)
    calendar = _calendar(dates)
    sales, prices = _demand_and_prices(products, stores, dates, calendar, rng)
    tables = _operational_tables(
        products=products,
        stores=stores,
        suppliers=suppliers,
        sales=sales,
        as_of=end,
        rng=rng,
        data_origin="synthetic",
    )
    raw_dir = settings.resolve("raw_sample")
    synthetic_dir = settings.resolve("synthetic")
    raw_dir.mkdir(parents=True, exist_ok=True)
    synthetic_dir.mkdir(parents=True, exist_ok=True)

    outputs = {
        "sales": sales,
        "calendar": calendar,
        "prices": prices,
        "products": tables["products"],
        "warehouses": tables["warehouses"],
        "suppliers": tables["suppliers"],
        "inventory": tables["inventory"],
        "purchase_orders": tables["purchase_orders"],
        "product_suppliers": tables["product_suppliers"],
    }
    raw_names = {"sales", "calendar", "prices"}
    for name, frame in outputs.items():
        destination = (raw_dir if name in raw_names else synthetic_dir) / f"{name}.csv"
        frame.to_csv(destination, index=False)
        logger.info("Wrote %s rows=%s path=%s", name, len(frame), destination)

    stats = {name: int(len(frame)) for name, frame in outputs.items()}
    stats.update(
        {
            "seed": settings.random_seed,
            "start_date": str(dates.min().date()),
            "end_date": str(dates.max().date()),
            "data_origin": "synthetic_sample",
            "company": "Helios Retail Europe (simulated)",
        }
    )
    _write_origin_note(synthetic_dir / "SYNTHETIC_DATA.md", stats, list(outputs))
    return stats


def generate_operational_overlay(
    settings: Settings,
    sales: pd.DataFrame,
    item_attributes: pd.DataFrame,
    as_of: pd.Timestamp,
) -> dict[str, pd.DataFrame]:
    """Build synthetic warehouses, suppliers, inventory and purchase orders for an existing sales history.

    Item identifiers and store identifiers are taken from the supplied sales.
    Costs, supplier behaviour, stock and purchase orders are simulated.
    """
    rng = np.random.default_rng(settings.random_seed)
    products = _products_from_sales(item_attributes, rng)
    stores = _stores_from_sales(sales)
    suppliers = _supplier_frame(settings, rng)
    tables = _operational_tables(products, stores, suppliers, sales, pd.Timestamp(as_of), rng, "synthetic")
    synthetic_dir = settings.resolve("synthetic")
    synthetic_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        path = synthetic_dir / f"{name}.csv"
        frame.to_csv(path, index=False)
        logger.info("Wrote synthetic overlay %s rows=%s", name, len(frame))
    return tables


def _product_frame(settings: Settings, rng: np.random.Generator) -> pd.DataFrame:
    rows = list(PRODUCTS)
    n = settings.profile.n_products
    if n > len(rows):
        departments = ("FOODS_1", "FOODS_2", "FOODS_3", "HOUSEHOLD_1", "HOUSEHOLD_2", "HOBBIES_1", "HOBBIES_2")
        for index in range(len(rows) + 1, n + 1):
            department = departments[(index - 1) % len(departments)]
            category = department.split("_")[0]
            rows.append(
                (
                    f"{department}_{index:03d}",
                    f"Synthetic {category.title()} Item {index}",
                    category,
                    department,
                    float(rng.uniform(2.0, 12.0)),
                    float(rng.uniform(6.0, 24.0)),
                )
            )
    selected = rows[:n]
    frame = pd.DataFrame(
        selected,
        columns=["product_id", "product_name", "category", "department", "cost_low", "price_high"],
    )
    cost_factor = rng.uniform(0.45, 0.70, size=len(frame))
    list_price = np.maximum(frame["price_high"].to_numpy(), frame["cost_low"].to_numpy() + 0.5)
    # Keep the curated shelf prices stable and only use the draw for extras.
    curated = min(len(frame), len(PRODUCTS))
    selling = frame["price_high"].to_numpy(dtype=float).copy()
    if len(frame) > curated:
        selling[curated:] = rng.uniform(6.0, 24.0, size=len(frame) - curated)
    unit_cost = np.round(selling * cost_factor, 2)
    moq = rng.choice([1, 6, 12], size=len(frame))
    active = np.ones(len(frame), dtype=bool)
    if len(frame) >= 5:
        active[-1] = False
    return pd.DataFrame(
        {
            "product_id": frame["product_id"],
            "product_name": frame["product_name"],
            "category": frame["category"],
            "department": frame["department"],
            "unit_cost": unit_cost,
            "selling_price": np.round(selling, 2),
            "minimum_order_quantity": moq.astype(int),
            "active_status": active,
            "data_origin": "synthetic",
        }
    )


def _store_frame(settings: Settings) -> pd.DataFrame:
    n = settings.profile.n_stores
    if n > len(STORES):
        raise ValueError(f"n_stores={n} exceeds the {len(STORES)} predefined European sites")
    rows = STORES[:n]
    return pd.DataFrame(
        rows,
        columns=[
            "store_id",
            "warehouse_id",
            "warehouse_name",
            "country",
            "city",
            "capacity",
            "storage_cost_per_unit",
        ],
    )


def _supplier_frame(settings: Settings, rng: np.random.Generator) -> pd.DataFrame:
    rows = [list(row) for row in SUPPLIERS]
    while len(rows) < settings.profile.n_suppliers:
        index = len(rows) + 1
        rows.append(
            [
                f"SUP_{index:03d}",
                f"Synthetic Supplier {index}",
                "Germany",
                int(rng.integers(5, 15)),
                float(rng.uniform(0.75, 0.95)),
                150.0,
                15000,
            ]
        )
    selected = rows[: settings.profile.n_suppliers]
    frame = pd.DataFrame(
        selected,
        columns=[
            "supplier_id",
            "supplier_name",
            "country",
            "average_lead_time_days",
            "reliability_score",
            "minimum_order_value",
            "capacity_units",
        ],
    )
    frame["data_origin"] = "synthetic"
    return frame


def _calendar(dates: pd.DatetimeIndex) -> pd.DataFrame:
    month_day = dates.strftime("%m-%d")
    event_name = np.array([None] * len(dates), dtype=object)
    event_type = np.array([None] * len(dates), dtype=object)
    for key, name, kind, _boost in EVENTS:
        mask = month_day == key
        event_name[mask] = name
        event_type[mask] = kind
    return pd.DataFrame(
        {
            "date": dates,
            "weekday": dates.day_name(),
            "wday": dates.dayofweek.astype(int),
            "month": dates.month.astype(int),
            "year": dates.year.astype(int),
            "event_name": event_name,
            "event_type": event_type,
        }
    )


def _demand_and_prices(
    products: pd.DataFrame,
    stores: pd.DataFrame,
    dates: pd.DatetimeIndex,
    calendar: pd.DataFrame,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    n_products = len(products)
    n_stores = len(stores)
    n_days = len(dates)
    categories = products["category"].to_numpy()
    base = np.array([CATEGORY_BASE[cat] for cat in categories]) * rng.uniform(0.65, 1.45, size=n_products)
    store_mult = rng.uniform(0.8, 1.25, size=n_stores)
    trend = rng.uniform(-0.00035, 0.0007, size=(n_products, n_stores))
    intermittency = np.where(categories == "HOBBIES", 0.28, 0.03)

    dow = dates.dayofweek.to_numpy()
    doy = dates.dayofyear.to_numpy()
    weekly = 1.0 + 0.18 * np.sin(2 * np.pi * dow / 7.0)
    weekend = np.where(dow >= 5, 1.16, 1.0)
    yearly = 1.0 + 0.12 * np.sin(2 * np.pi * (doy - 300) / 365.25)
    boost = np.ones(n_days)
    event_lookup = {key: mult for key, _name, _kind, mult in EVENTS}
    for position, month_day in enumerate(dates.strftime("%m-%d")):
        boost[position] = event_lookup.get(month_day, 1.0)
    day_index = np.arange(n_days)
    level = base[:, None, None] * store_mult[None, :, None] * (1.0 + trend[:, :, None] * day_index[None, None, :])
    expected = level * weekly[None, None, :] * weekend[None, None, :] * yearly[None, None, :] * boost[None, None, :]
    noise = rng.normal(1.0, 0.08, size=expected.shape)
    keep = rng.random(expected.shape) > intermittency[:, None, None]
    sales = np.where(keep, np.clip(np.rint(expected * noise), 0, None), 0).astype(np.int32)

    n_periods = int(np.ceil(n_days / 28))
    shocks = 1.0 + rng.uniform(-0.03, 0.04, size=(n_products, n_stores, n_periods))
    factors = np.cumprod(shocks, axis=2)
    period_index = np.minimum(day_index // 28, n_periods - 1)
    list_price = products["selling_price"].to_numpy(dtype=float)
    price_grid = list_price[:, None, None] * factors[:, :, period_index]
    prices = np.clip(np.round(price_grid, 2), 0.5, None)

    product_idx, store_idx, day_idx = np.meshgrid(
        np.arange(n_products), np.arange(n_stores), np.arange(n_days), indexing="ij"
    )
    product_idx = product_idx.ravel()
    store_idx = store_idx.ravel()
    day_idx = day_idx.ravel()
    sales_frame = pd.DataFrame(
        {
            "item_id": products["product_id"].to_numpy()[product_idx],
            "dept_id": products["department"].to_numpy()[product_idx],
            "cat_id": products["category"].to_numpy()[product_idx],
            "store_id": stores["store_id"].to_numpy()[store_idx],
            "state_id": stores["country"].to_numpy()[store_idx],
            "date": dates.to_numpy()[day_idx],
            "sales": sales.ravel(),
            "data_origin": "synthetic_sample",
        }
    )
    price_frame = pd.DataFrame(
        {
            "item_id": products["product_id"].to_numpy()[product_idx],
            "store_id": stores["store_id"].to_numpy()[store_idx],
            "date": dates.to_numpy()[day_idx],
            "sell_price": prices.ravel(),
            "data_origin": "synthetic",
        }
    )
    return sales_frame, price_frame


def _operational_tables(
    products: pd.DataFrame,
    stores: pd.DataFrame,
    suppliers: pd.DataFrame,
    sales: pd.DataFrame,
    as_of: pd.Timestamp,
    rng: np.random.Generator,
    data_origin: str,
) -> dict[str, pd.DataFrame]:
    warehouses = stores.rename(columns={"country": "country"}).copy()
    warehouses = pd.DataFrame(
        {
            "warehouse_id": stores["warehouse_id"],
            "warehouse_name": stores["warehouse_name"],
            "country": stores["country"],
            "city": stores["city"],
            "capacity": stores["capacity"].astype(float),
            "storage_cost_per_unit": stores["storage_cost_per_unit"].astype(float),
            "store_id": stores["store_id"],
            "data_origin": data_origin,
        }
    )
    store_to_warehouse = dict(zip(stores["store_id"], stores["warehouse_id"], strict=True))
    product_suppliers = _assign_suppliers(products, suppliers, rng, data_origin)
    primary = product_suppliers[product_suppliers["is_primary"]].set_index("product_id")
    recent_start = as_of - pd.Timedelta(days=27)
    recent = sales[sales["date"] >= recent_start]
    averages = recent.groupby(["item_id", "store_id"])["sales"].mean()

    inventory_rows: list[dict[str, Any]] = []
    purchase_rows: list[dict[str, Any]] = []
    po_number = 1
    inv_number = 1
    product_lookup = products.set_index("product_id")
    supplier_lookup = suppliers.set_index("supplier_id")
    series = sales.groupby(["item_id", "store_id"], sort=False).size().index
    for item_id, store_id in series:
        avg = float(averages.get((item_id, store_id), 1.0))
        cover = int(rng.choice(COVER_DAYS, p=COVER_PROBS))
        current = max(0, int(round(avg * cover)))
        reserved = int(round(current * float(rng.uniform(0.0, 0.08))))
        available = current - reserved
        warehouse_id = store_to_warehouse[store_id]
        inventory_rows.append(
            {
                "inventory_id": f"INV-{inv_number:06d}",
                "product_id": item_id,
                "warehouse_id": warehouse_id,
                "current_stock": current,
                "reserved_stock": reserved,
                "available_stock": available,
                "safety_stock": 0.0,
                "last_updated": as_of,
                "data_origin": data_origin,
            }
        )
        inv_number += 1
        supplier_id = str(primary.loc[item_id, "supplier_id"])
        supplier = supplier_lookup.loc[supplier_id]
        product = product_lookup.loc[item_id]
        lead = max(1, int(supplier["average_lead_time_days"]))
        moq = int(product["minimum_order_quantity"])
        order_dates = pd.date_range(sales["date"].min() + pd.Timedelta(days=14), as_of, freq="30D")
        for order_date in order_dates:
            noise = int(rng.integers(-1, 3))
            expected_lead = max(1, lead + noise)
            expected = order_date + pd.Timedelta(days=expected_lead)
            quantity = max(moq, int(round(max(avg, 1.0) * float(rng.uniform(14, 32)))))
            reliability = float(supplier["reliability_score"])
            age_days = (as_of - order_date).days
            if age_days < expected_lead:
                status = "OPEN"
                actual = pd.NaT
            elif rng.random() < 0.03:
                status = "CANCELLED"
                actual = pd.NaT
            else:
                delay = int(rng.integers(-1, 3) if rng.random() < reliability else rng.integers(1, 8))
                actual_ts = expected + pd.Timedelta(days=delay)
                if actual_ts > as_of:
                    status = "OPEN"
                    actual = pd.NaT
                elif actual_ts > expected:
                    status = "LATE"
                    actual = actual_ts
                else:
                    status = "DELIVERED"
                    actual = actual_ts
            purchase_rows.append(
                {
                    "purchase_order_id": f"PO-{po_number:06d}",
                    "supplier_id": supplier_id,
                    "product_id": item_id,
                    "warehouse_id": warehouse_id,
                    "order_quantity": quantity,
                    "unit_cost": float(product["unit_cost"]),
                    "order_date": order_date,
                    "expected_delivery_date": expected,
                    "actual_delivery_date": actual,
                    "order_status": status,
                    "data_origin": data_origin,
                }
            )
            po_number += 1

    products_out = products.copy()
    products_out["data_origin"] = data_origin
    suppliers_out = suppliers.copy()
    suppliers_out["data_origin"] = data_origin
    return {
        "products": products_out,
        "warehouses": warehouses,
        "suppliers": suppliers_out,
        "inventory": pd.DataFrame(inventory_rows),
        "purchase_orders": pd.DataFrame(purchase_rows),
        "product_suppliers": product_suppliers,
    }


def _assign_suppliers(
    products: pd.DataFrame,
    suppliers: pd.DataFrame,
    rng: np.random.Generator,
    data_origin: str,
) -> pd.DataFrame:
    supplier_ids = suppliers["supplier_id"].tolist()
    rows: list[dict[str, Any]] = []
    for index, product_id in enumerate(products["product_id"].tolist()):
        primary = supplier_ids[index % len(supplier_ids)]
        rows.append(
            {
                "product_id": product_id,
                "supplier_id": primary,
                "is_primary": True,
                "data_origin": data_origin,
            }
        )
        if rng.random() < 0.25 and len(supplier_ids) > 1:
            secondary = supplier_ids[(index + 1 + int(rng.integers(0, len(supplier_ids) - 1))) % len(supplier_ids)]
            if secondary != primary:
                rows.append(
                    {
                        "product_id": product_id,
                        "supplier_id": secondary,
                        "is_primary": False,
                        "data_origin": data_origin,
                    }
                )
    return pd.DataFrame(rows)


def _products_from_sales(item_attributes: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    frame = item_attributes.copy()
    if "product_id" not in frame.columns:
        frame = frame.rename(columns={"item_id": "product_id"})
    if "product_name" not in frame.columns:
        frame["product_name"] = "Synthetic name for " + frame["product_id"].astype(str)
    if "category" not in frame.columns and "cat_id" in frame.columns:
        frame["category"] = frame["cat_id"]
    if "department" not in frame.columns and "dept_id" in frame.columns:
        frame["department"] = frame["dept_id"]
    if "selling_price" not in frame.columns:
        frame["selling_price"] = np.round(rng.uniform(4.0, 20.0, size=len(frame)), 2)
    if "unit_cost" not in frame.columns:
        frame["unit_cost"] = np.round(frame["selling_price"] * rng.uniform(0.5, 0.7, size=len(frame)), 2)
    if "minimum_order_quantity" not in frame.columns:
        frame["minimum_order_quantity"] = rng.choice([1, 6, 12], size=len(frame))
    if "active_status" not in frame.columns:
        frame["active_status"] = True
    columns = [
        "product_id",
        "product_name",
        "category",
        "department",
        "unit_cost",
        "selling_price",
        "minimum_order_quantity",
        "active_status",
    ]
    return frame[columns].drop_duplicates("product_id")


def _stores_from_sales(sales: pd.DataFrame) -> pd.DataFrame:
    store_ids = sorted(sales["store_id"].dropna().astype(str).unique())
    predefined = {row[0]: row for row in STORES}
    rows = []
    for store_id in store_ids:
        if store_id in predefined:
            rows.append(predefined[store_id])
        else:
            rows.append(
                (
                    store_id,
                    f"WH_{store_id}",
                    f"Synthetic facility for {store_id}",
                    "Simulated",
                    f"Synthetic city for {store_id}",
                    100000,
                    0.02,
                )
            )
    return pd.DataFrame(
        rows,
        columns=[
            "store_id",
            "warehouse_id",
            "warehouse_name",
            "country",
            "city",
            "capacity",
            "storage_cost_per_unit",
        ],
    )


def _write_origin_note(path: Path, stats: dict[str, Any], tables: list[str]) -> None:
    lines = [
        "# Synthetic data",
        "",
        "All files in this directory, and the sample demand files in `data/raw/sample/`,",
        "are simulated records for the fictional company Helios Retail Europe.",
        "",
        "They are not the Kaggle M5 dataset, not the UCI Online Retail II dataset,",
        "and not extracts from a real supplier, warehouse or procurement system.",
        "",
        f"- Generator: `src/ingestion/synthetic_generator.py`",
        f"- Random seed: `{stats.get('seed')}`",
        f"- History window: `{stats.get('start_date')}` to `{stats.get('end_date')}`",
        "",
        "## Tables",
        "",
    ]
    for name in tables:
        lines.append(f"- `{name}`: {stats.get(name, 'n/a')} rows. Origin: synthetic.")
    lines.extend(
        [
            "",
            "Raw inventory `safety_stock` is a placeholder zero. The platform calculates",
            "safety stock later from demand variability and supplier lead time.",
            "",
            "Supplier names, reliability scores, lead times, purchase orders and stock",
            "positions are simulated so the inventory and supplier modules have a",
            "complete, reproducible schema.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")
