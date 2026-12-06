"""Session lifecycle API endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Response, status

from backend.app.dependencies import SessionStoreDep, SettingsDep
from backend.app.nlp.context import SessionContextManager
from backend.app.schemas.session import SessionCreateRequest, SessionResponse
from backend.app.schemas.system import StandardErrorResponse

router = APIRouter(prefix="/sessions", tags=["sessions"])


@router.post(
    "",
    response_model=SessionResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create communication session",
    responses={
        400: {"model": StandardErrorResponse},
        422: {"model": StandardErrorResponse},
    },
)
async def create_session(
    payload: SessionCreateRequest,
    store: SessionStoreDep,
    settings: SettingsDep,
) -> SessionResponse:
    """Create a new session with validated language pair and TTL."""
    return await store.create(
        payload,
        allow_arsl_research=settings.allow_arsl_research_sessions,
    )


@router.get(
    "/{session_id}",
    response_model=SessionResponse,
    summary="Get active session",
    responses={404: {"model": StandardErrorResponse}},
)
async def get_session(session_id: str, store: SessionStoreDep) -> SessionResponse:
    """Retrieve an active session or return 404 if missing or expired."""
    return await store.get(session_id)


@router.delete(
    "/{session_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete session",
    responses={404: {"model": StandardErrorResponse}},
)
async def delete_session(session_id: str, store: SessionStoreDep) -> Response:
    """Delete an existing session or return 404 if missing or expired."""
    await store.delete(session_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.delete(
    "/{session_id}/context",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Clear bounded conversation context without deleting the session",
    responses={404: {"model": StandardErrorResponse}},
)
async def clear_session_context(session_id: str, store: SessionStoreDep) -> Response:
    """Clear stored context history for an active session cleanly."""
    await SessionContextManager(store).clear_context(session_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
