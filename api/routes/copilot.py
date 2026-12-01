"""Copilot route. It cannot place orders or change stock."""

from fastapi import APIRouter, Depends

from api.deps import get_settings
from api.schemas.responses import ChatRequest, ChatResponse
from src.assistant.copilot import answer_question
from src.common.config import Settings

router = APIRouter(tags=["copilot"])


@router.post("/copilot/chat", response_model=ChatResponse)
def chat(body: ChatRequest, settings: Settings = Depends(get_settings)) -> ChatResponse:
    return ChatResponse(**answer_question(body.message, settings))
