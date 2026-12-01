"""FastAPI application."""

from __future__ import annotations

import time
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from src.common.config import Settings, load_settings
from src.common.exceptions import DataNotAvailableError, DataValidationError, OptimizationError, SupplyChainError
from src.common.logging import configure_logging, get_logger
from api.routes import catalog, copilot, forecast, health, inventory, models, sales, suppliers

logger = get_logger(__name__)


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build the API. Tests pass an isolated settings object."""
    resolved = settings or load_settings()
    env_file = resolved.project_root / ".env"
    if env_file.exists():
        load_dotenv(env_file, override=False)
    configure_logging(resolved)
    app = FastAPI(
        title=resolved.project_name,
        version="1.0.0",
        description=(
            "Local API for demand forecasts, inventory risk, replenishment recommendations "
            "and the deterministic supply-chain copilot. The copilot cannot place orders."
        ),
    )
    app.state.settings = resolved
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def log_requests(request: Request, call_next):
        started = time.perf_counter()
        response = await call_next(request)
        elapsed = (time.perf_counter() - started) * 1000
        logger.info("%s %s %s %.1fms", request.method, request.url.path, response.status_code, elapsed)
        return response

    @app.exception_handler(DataNotAvailableError)
    async def missing_data(_request: Request, exc: DataNotAvailableError) -> JSONResponse:
        return JSONResponse(status_code=409, content={"detail": str(exc), "error_code": "data_not_available"})

    @app.exception_handler(DataValidationError)
    async def invalid(_request: Request, exc: DataValidationError) -> JSONResponse:
        return JSONResponse(status_code=422, content={"detail": str(exc), "error_code": "validation_error"})

    @app.exception_handler(OptimizationError)
    async def optimization_failed(_request: Request, exc: OptimizationError) -> JSONResponse:
        return JSONResponse(status_code=422, content={"detail": str(exc), "error_code": "optimization_error"})

    @app.exception_handler(SupplyChainError)
    async def platform_error(_request: Request, exc: SupplyChainError) -> JSONResponse:
        return JSONResponse(status_code=400, content={"detail": str(exc), "error_code": "platform_error"})

    app.include_router(health.router)
    app.include_router(catalog.router, prefix="/api")
    app.include_router(sales.router, prefix="/api")
    app.include_router(forecast.router, prefix="/api")
    app.include_router(inventory.router, prefix="/api")
    app.include_router(suppliers.router, prefix="/api")
    app.include_router(models.router, prefix="/api")
    app.include_router(copilot.router, prefix="/api")
    return app


app = create_app()
