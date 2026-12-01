"""Inventory and optimization routes."""

from fastapi import APIRouter, Depends, Query

from api.deps import get_settings
from api.schemas.responses import OptimizeRequest
from api.routes.forecast import _records
from src.common.config import Settings
from src.optimization.scenarios import run_optimization
from src.serving.queries import PlatformData
from api.deps import get_data

router = APIRouter(tags=["inventory"])


@router.get("/inventory/summary")
def inventory_summary(data: PlatformData = Depends(get_data)) -> dict:
    frame = data.inventory_positions()
    return {
        "sku_positions": int(len(frame)),
        "inventory_value": float((frame["current_stock"] * frame["unit_cost"]).sum()),
        "available_units": float(frame["available_stock"].sum()),
        "risk_counts": frame["risk_level"].value_counts().to_dict(),
        "overstock_count": int(frame["overstock"].sum()),
        "as_of_date": None if frame.empty else str(frame["as_of_date"].iloc[0]),
        "source": "data/gold/inventory_position.parquet",
    }


@router.get("/inventory/risks")
def inventory_risks(
    risk_level: str | None = None,
    warehouse_id: str | None = None,
    category: str | None = None,
    limit: int = Query(default=500, ge=1, le=5000),
    data: PlatformData = Depends(get_data),
) -> list[dict]:
    frame = data.inventory_positions(risk_level=risk_level, warehouse_id=warehouse_id, category=category)
    return _records(frame.head(limit))


@router.get("/inventory/recommendations")
def recommendations(
    limit: int = Query(default=500, ge=1, le=5000),
    data: PlatformData = Depends(get_data),
) -> list[dict]:
    return _records(data.recommendations(limit=limit))


@router.post("/inventory/optimize")
def optimize(body: OptimizeRequest, settings: Settings = Depends(get_settings)) -> dict:
    scenario = body.model_dump(exclude_none=True)
    save = bool(scenario.pop("save", False))
    result = run_optimization(settings, scenario=scenario, save=save)
    result.pop("recommendation_rows", None)
    return result
