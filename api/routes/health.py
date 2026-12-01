"""Health route."""

from fastapi import APIRouter, Depends

from api.deps import get_data
from api.schemas.responses import HealthResponse
from src.serving.queries import PlatformData

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health(data: PlatformData = Depends(get_data)) -> HealthResponse:
    return HealthResponse(**data.health())
