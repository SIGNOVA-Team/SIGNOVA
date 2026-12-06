"""Session management protocol and ephemeral in-memory TTL store."""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Protocol, runtime_checkable
from uuid import uuid4

from backend.app.errors import LanguageBoundaryError, SessionNotFoundError
from backend.app.schemas.common import SignLanguage
from backend.app.schemas.session import (
    ContextTurn,
    SessionCreateRequest,
    SessionResponse,
    SessionStatus,
)


@runtime_checkable
class SessionStore(Protocol):
    """Storage abstraction for ephemeral conversation sessions."""

    async def create(
        self,
        request: SessionCreateRequest,
        *,
        allow_arsl_research: bool = True,
    ) -> SessionResponse: ...

    async def get(self, session_id: str) -> SessionResponse: ...

    async def delete(self, session_id: str) -> None: ...

    async def append_context_turn(self, session_id: str, turn: ContextTurn) -> SessionResponse: ...

    async def purge_expired(self) -> int: ...


@dataclass
class _SessionRecord:
    session_id: str
    request: SessionCreateRequest
    ttl_seconds: int
    max_context_turns: int
    created_at: datetime
    expires_at: datetime
    context_history: deque[ContextTurn] = field(default_factory=deque)


class InMemorySessionStore:
    """Thread/async-safe in-memory session store with TTL and bounded context history.

    Never stores raw audio or video bytes; retains only bounded sanitized metadata turns.
    """

    def __init__(
        self,
        *,
        ttl_seconds: int = 900,
        max_context_turns: int = 10,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        if ttl_seconds < 1:
            raise ValueError("ttl_seconds must be >= 1.")
        if max_context_turns < 1:
            raise ValueError("max_context_turns must be >= 1.")
        self.ttl_seconds = ttl_seconds
        self.max_context_turns = max_context_turns
        self._clock = clock or (lambda: datetime.now(UTC))
        self._records: dict[str, _SessionRecord] = {}
        self._lock = asyncio.Lock()

    def _utc_now(self) -> datetime:
        now = self._clock()
        if now.tzinfo is None or now.utcoffset() is None:
            raise ValueError("SessionStore clock must return a timezone-aware datetime.")
        return now.astimezone(UTC)

    def _to_response(self, record: _SessionRecord) -> SessionResponse:
        return SessionResponse(
            session_id=record.session_id,
            status=SessionStatus.ACTIVE,
            language_pair=record.request.language_pair,
            client_locale=record.request.client_locale,
            ttl_seconds=record.ttl_seconds,
            max_context_turns=record.max_context_turns,
            created_at=record.created_at,
            expires_at=record.expires_at,
            context_history=list(record.context_history),
        )

    def _is_expired(self, record: _SessionRecord, now: datetime) -> bool:
        return now >= record.expires_at

    async def create(
        self,
        request: SessionCreateRequest,
        *,
        allow_arsl_research: bool = False,
    ) -> SessionResponse:
        if request.language_pair.sign_language == SignLanguage.ARSL and not allow_arsl_research:
            raise LanguageBoundaryError(
                "ArSL research sessions are disabled in this deployment.",
                details={"sign_language": request.language_pair.sign_language.value},
            )

        now = self._utc_now()
        session_id = f"sess_{uuid4().hex[:16]}"
        record = _SessionRecord(
            session_id=session_id,
            request=request,
            ttl_seconds=self.ttl_seconds,
            max_context_turns=self.max_context_turns,
            created_at=now,
            expires_at=now + timedelta(seconds=self.ttl_seconds),
            context_history=deque(maxlen=self.max_context_turns),
        )
        async with self._lock:
            self._records[session_id] = record
        return self._to_response(record)

    async def get(self, session_id: str) -> SessionResponse:
        now = self._utc_now()
        async with self._lock:
            record = self._records.get(session_id)
            if record is None:
                raise SessionNotFoundError(session_id)
            if self._is_expired(record, now):
                del self._records[session_id]
                raise SessionNotFoundError(session_id)
            return self._to_response(record)

    async def delete(self, session_id: str) -> None:
        now = self._utc_now()
        async with self._lock:
            record = self._records.get(session_id)
            if record is None:
                raise SessionNotFoundError(session_id)
            expired = self._is_expired(record, now)
            del self._records[session_id]
            if expired:
                raise SessionNotFoundError(session_id)

    async def append_context_turn(self, session_id: str, turn: ContextTurn) -> SessionResponse:
        now = self._utc_now()
        async with self._lock:
            record = self._records.get(session_id)
            if record is None:
                raise SessionNotFoundError(session_id)
            if self._is_expired(record, now):
                del self._records[session_id]
                raise SessionNotFoundError(session_id)
            record.context_history.append(turn)
            return self._to_response(record)

    async def purge_expired(self) -> int:
        now = self._utc_now()
        async with self._lock:
            expired_ids = [
                sid for sid, record in self._records.items() if self._is_expired(record, now)
            ]
            for sid in expired_ids:
                del self._records[sid]
            return len(expired_ids)
