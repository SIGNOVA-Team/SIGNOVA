"""Pydantic v2 contracts for session creation, retrieval, and bounded context."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, field_validator

from backend.app.schemas.common import LanguagePair, TranslationDirection


class SessionStatus(StrEnum):
    """Lifecycle status for a communication session."""

    ACTIVE = "active"


class ContextTurn(BaseModel):
    """Bounded sanitized conversational turn (never stores raw audio or video)."""

    model_config = ConfigDict(extra="forbid")

    request_id: str = Field(min_length=1)
    direction: TranslationDirection
    sign_language: str
    spoken_language: str
    glosses: list[str] = Field(default_factory=list)
    text: str | None = None
    confirmed: bool = False
    timestamp: datetime

    @field_validator("timestamp")
    @classmethod
    def _ensure_utc_timestamp(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("ContextTurn timestamp must be timezone-aware UTC.")
        return value.astimezone(UTC)


class SessionCreateRequest(BaseModel):
    """Request body to initialize a new SIGNOVA communication session."""

    model_config = ConfigDict(extra="forbid")

    language_pair: LanguagePair = Field(default_factory=LanguagePair)
    client_locale: str = Field(default="ar-EG", pattern=r"^(ar-EG|en)$")


class SessionResponse(BaseModel):
    """Response representation of an active SIGNOVA session."""

    model_config = ConfigDict(extra="forbid")

    session_id: str
    status: SessionStatus = SessionStatus.ACTIVE
    language_pair: LanguagePair
    client_locale: str
    ttl_seconds: int = Field(ge=1)
    max_context_turns: int = Field(ge=1)
    created_at: datetime
    expires_at: datetime
    context_history: list[ContextTurn] = Field(default_factory=list)
