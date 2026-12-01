"""Supplier performance route."""

from fastapi import APIRouter, Depends

from api.deps import get_data
from api.routes.forecast import _records
from src.serving.queries import PlatformData

router = APIRouter(tags=["suppliers"])


@router.get("/suppliers/performance")
def supplier_performance(data: PlatformData = Depends(get_data)) -> list[dict]:
    frame = data.supplier_performance()
    return _records(frame)
