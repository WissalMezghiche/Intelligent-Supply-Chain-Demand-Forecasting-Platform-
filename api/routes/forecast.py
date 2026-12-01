"""Forecast routes."""

from fastapi import APIRouter, Depends, Query

from api.deps import get_data
from src.serving.queries import PlatformData

router = APIRouter(tags=["forecast"])


@router.get("/forecast")
def forecast_list(
    limit: int = Query(default=500, ge=1, le=100000),
    data: PlatformData = Depends(get_data),
) -> list[dict]:
    frame = data.forecasts(limit=limit)
    return _records(frame)


@router.get("/forecast/{product_id}")
def forecast_product(
    product_id: str,
    store_id: str | None = None,
    data: PlatformData = Depends(get_data),
) -> dict:
    frame = data.forecasts(product_id=product_id, store_id=store_id, limit=5000)
    return {
        "product_id": product_id,
        "store_id": store_id,
        "points": _records(frame),
        "total_predicted_demand": float(frame["predicted_demand"].sum()),
        "model_version": None if frame.empty else str(frame["model_version"].iloc[0]),
        "forecast_start": str(frame["forecast_date"].min())[:10],
        "forecast_end": str(frame["forecast_date"].max())[:10],
        "source": "data/gold/forecasts.parquet",
    }


def _records(frame) -> list[dict]:
    copied = frame.copy()
    for column in copied.columns:
        if str(copied[column].dtype).startswith("datetime"):
            copied[column] = copied[column].astype(str)
    return copied.to_dict(orient="records")
