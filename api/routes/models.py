"""Model metrics and experiment ledger."""

from fastapi import APIRouter, Depends

from api.deps import get_data
from src.serving.queries import PlatformData

router = APIRouter(tags=["models"])


@router.get("/models/metrics")
def model_metrics(data: PlatformData = Depends(get_data)) -> dict:
    payload = data.model_metrics()
    payload["monitoring"] = "offline_holdout"
    payload["monitoring_note"] = (
        "These metrics are the offline holdout evaluation. "
        "The platform does not invent production drift."
    )
    return payload


@router.get("/models/experiments")
def experiments(data: PlatformData = Depends(get_data)) -> list[dict]:
    return data.experiments()
