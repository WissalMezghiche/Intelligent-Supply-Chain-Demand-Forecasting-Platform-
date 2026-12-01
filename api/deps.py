"""Shared API dependencies."""

from __future__ import annotations

from fastapi import Request

from src.common.config import Settings
from src.serving.queries import PlatformData


def get_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_data(request: Request) -> PlatformData:
    return PlatformData(get_settings(request))
