"""Unit tests for SessionStore protocol, TTL expiration, and bounded context history."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta, timezone

import pytest
from pydantic import ValidationError

from backend.app.errors import LanguageBoundaryError, SessionNotFoundError
from backend.app.schemas.common import (
    LanguagePair,
    SignLanguage,
    SpokenLanguage,
    TranslationDirection,
)
from backend.app.schemas.session import ContextTurn, SessionCreateRequest
from backend.app.sessions.store import InMemorySessionStore, SessionStore
from backend.tests.conftest import ManualClock


@pytest.mark.anyio
async def test_session_store_protocol_compliance(session_store: InMemorySessionStore) -> None:
    assert isinstance(session_store, SessionStore)


@pytest.mark.anyio
async def test_session_create_retrieve_and_delete(session_store: InMemorySessionStore) -> None:
    created = await session_store.create(SessionCreateRequest())
    assert created.session_id.startswith("sess_")
    assert created.language_pair.sign_language == SignLanguage.ESL
    assert created.language_pair.spoken_language == SpokenLanguage.AR_EG

    fetched = await session_store.get(created.session_id)
    assert fetched.session_id == created.session_id

    await session_store.delete(created.session_id)
    with pytest.raises(SessionNotFoundError):
        await session_store.get(created.session_id)


@pytest.mark.anyio
async def test_session_expiration_and_purge(
    manual_clock: ManualClock,
    session_store: InMemorySessionStore,
) -> None:
    created = await session_store.create(SessionCreateRequest())
    manual_clock.advance(59)
    still_active = await session_store.get(created.session_id)
    assert still_active.session_id == created.session_id

    manual_clock.advance(1)
    with pytest.raises(SessionNotFoundError):
        await session_store.get(created.session_id)

    second = await session_store.create(SessionCreateRequest())
    manual_clock.advance(61)
    purged_count = await session_store.purge_expired()
    assert purged_count == 1

    with pytest.raises(SessionNotFoundError):
        await session_store.delete(second.session_id)


@pytest.mark.anyio
async def test_bounded_context_history(session_store: InMemorySessionStore) -> None:
    created = await session_store.create(
        SessionCreateRequest(
            language_pair=LanguagePair(
                sign_language=SignLanguage.ASL,
                spoken_language=SpokenLanguage.EN,
            ),
            client_locale="en",
        )
    )

    for idx in range(5):
        updated = await session_store.append_context_turn(
            created.session_id,
            ContextTurn(
                request_id=f"req_{idx}",
                direction=TranslationDirection.SIGN_TO_SPEECH,
                sign_language="ASL",
                spoken_language="en",
                glosses=[f"TOKEN_{idx}"],
                text=f"turn {idx}",
                confirmed=True,
                timestamp=datetime(2026, 12, 6, 12, 0, idx, tzinfo=UTC),
            ),
        )

    assert len(updated.context_history) == 3
    assert [turn.request_id for turn in updated.context_history] == ["req_2", "req_3", "req_4"]


@pytest.mark.anyio
async def test_arsl_session_blocked_when_disabled(session_store: InMemorySessionStore) -> None:
    request = SessionCreateRequest(
        language_pair=LanguagePair(
            sign_language=SignLanguage.ARSL,
            spoken_language=SpokenLanguage.AR_MSA,
            is_research_only=True,
        )
    )
    with pytest.raises(LanguageBoundaryError):
        await session_store.create(request, allow_arsl_research=False)


@pytest.mark.anyio
async def test_concurrent_session_access_and_context_limits(
    session_store: InMemorySessionStore,
) -> None:
    created = await asyncio.gather(
        *(session_store.create(SessionCreateRequest()) for _ in range(8))
    )
    session_ids = [item.session_id for item in created]
    assert len(set(session_ids)) == 8

    fetched = await asyncio.gather(*(session_store.get(sid) for sid in session_ids))
    assert [item.session_id for item in fetched] == session_ids

    target_id = session_ids[0]
    await asyncio.gather(
        *(
            session_store.append_context_turn(
                target_id,
                ContextTurn(
                    request_id=f"conc_{idx}",
                    direction=TranslationDirection.SIGN_TO_SPEECH,
                    sign_language="ESL",
                    spoken_language="ar-EG",
                    glosses=[f"G_{idx}"],
                    text=f"t_{idx}",
                    confirmed=True,
                    timestamp=datetime(2026, 12, 6, 12, 0, idx, tzinfo=UTC),
                ),
            )
            for idx in range(6)
        )
    )
    after = await session_store.get(target_id)
    assert len(after.context_history) == 3

    await asyncio.gather(*(session_store.delete(sid) for sid in session_ids))
    for sid in session_ids:
        with pytest.raises(SessionNotFoundError):
            await session_store.get(sid)


@pytest.mark.anyio
async def test_utc_handling_and_no_raw_media_persistence() -> None:
    # Naive clock must be rejected rather than causing silent offset errors.
    naive_store = InMemorySessionStore(clock=lambda: datetime(2026, 12, 6, 12, 0, 0))
    with pytest.raises(ValueError, match="timezone-aware"):
        await naive_store.create(SessionCreateRequest())

    # Non-UTC aware clock and ContextTurn timestamps are normalized to UTC.
    cairo_tz = timezone(timedelta(hours=2))
    aware_store = InMemorySessionStore(
        ttl_seconds=60,
        clock=lambda: datetime(2026, 12, 6, 14, 0, 0, tzinfo=cairo_tz),
    )
    sess = await aware_store.create(SessionCreateRequest())
    assert sess.created_at == datetime(2026, 12, 6, 12, 0, 0, tzinfo=UTC)

    turn = ContextTurn(
        request_id="req_tz",
        direction=TranslationDirection.SIGN_TO_SPEECH,
        sign_language="ESL",
        spoken_language="ar-EG",
        timestamp=datetime(2026, 12, 6, 14, 0, 5, tzinfo=cairo_tz),
    )
    assert turn.timestamp == datetime(2026, 12, 6, 12, 0, 5, tzinfo=UTC)

    # Naive ContextTurn timestamp and raw audio/video fields must be rejected.
    with pytest.raises(ValidationError, match="timezone-aware"):
        ContextTurn(
            request_id="req_naive",
            direction=TranslationDirection.SIGN_TO_SPEECH,
            sign_language="ESL",
            spoken_language="ar-EG",
            timestamp=datetime(2026, 12, 6, 12, 0, 0),
        )

    with pytest.raises(ValidationError):
        ContextTurn(
            request_id="req_media",
            direction=TranslationDirection.SPEECH_TO_SIGN,
            sign_language="ESL",
            spoken_language="ar-EG",
            timestamp=datetime(2026, 12, 6, 12, 0, 0, tzinfo=UTC),
            raw_audio=b"pcm_bytes",  # type: ignore[call-arg]
        )
