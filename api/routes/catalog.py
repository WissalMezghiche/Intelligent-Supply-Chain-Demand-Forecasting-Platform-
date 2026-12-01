"""Product and warehouse routes."""

from fastapi import APIRouter, Depends, Query

from api.deps import get_data
from api.schemas.responses import Product, Warehouse
from src.serving.queries import PlatformData

router = APIRouter(tags=["catalog"])


@router.get("/products", response_model=list[Product])
def products(
    search: str | None = None,
    limit: int = Query(default=100, ge=1, le=5000),
    offset: int = Query(default=0, ge=0),
    data: PlatformData = Depends(get_data),
) -> list[dict]:
    frame = data.products(search=search, limit=limit, offset=offset)
    return frame.to_dict(orient="records")


@router.get("/warehouses", response_model=list[Warehouse])
def warehouses(data: PlatformData = Depends(get_data)) -> list[dict]:
    return data.warehouses().to_dict(orient="records")
