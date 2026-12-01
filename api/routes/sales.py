"""Sales summary route."""

from fastapi import APIRouter, Depends

from api.deps import get_data
from api.schemas.responses import SalesSummary
from src.serving.queries import PlatformData

router = APIRouter(tags=["sales"])


@router.get("/sales/summary", response_model=SalesSummary)
def sales_summary(data: PlatformData = Depends(get_data)) -> SalesSummary:
    return SalesSummary(**data.sales_summary())
