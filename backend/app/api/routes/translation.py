"""Sign-to-text translation boundary endpoint for REST/WebSocket integration."""

from __future__ import annotations

from fastapi import APIRouter

from backend.app.dependencies import SignToTextServiceDep
from backend.app.schemas.system import StandardErrorResponse
from backend.app.schemas.translation import TranslationRequest, TranslationResponse

router = APIRouter(prefix="/translate", tags=["translation"])


@router.post(
    "/sign-to-text",
    response_model=TranslationResponse,
    summary="Evaluate CV prediction and translate sign glosses to text",
    responses={
        400: {"model": StandardErrorResponse},
        404: {"model": StandardErrorResponse},
        422: {"model": StandardErrorResponse},
    },
)
async def translate_sign_to_text(
    payload: TranslationRequest,
    service: SignToTextServiceDep,
) -> TranslationResponse:
    """Execute the guarded Sign-to-Text translation boundary pipeline."""
    return await service.translate_sign_to_text(payload)
