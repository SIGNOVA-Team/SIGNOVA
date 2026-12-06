"""Shared test fixtures for SIGNOVA backend unit and integration tests."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient

from backend.app.config import BackendSettings
from backend.app.main import create_app
from backend.app.sessions.store import InMemorySessionStore


class ManualClock:
    """Deterministic UTC clock for testing session expiration without sleeping."""

    def __init__(self, initial: datetime | None = None) -> None:
        self.now = initial or datetime(2026, 12, 6, 12, 0, 0, tzinfo=UTC)

    def __call__(self) -> datetime:
        return self.now

    def advance(self, seconds: int) -> None:
        self.now = self.now + timedelta(seconds=seconds)


@pytest.fixture
def manual_clock() -> ManualClock:
    return ManualClock()


@pytest.fixture
def test_settings() -> BackendSettings:
    return BackendSettings(
        environment="test",
        session_ttl_seconds=60,
        session_max_context_turns=3,
        cv_acceptance_threshold=0.75,
        cors_origins=["http://localhost:5173"],
    )


@pytest.fixture
def session_store(
    manual_clock: ManualClock, test_settings: BackendSettings
) -> InMemorySessionStore:
    return InMemorySessionStore(
        ttl_seconds=test_settings.session_ttl_seconds,
        max_context_turns=test_settings.session_max_context_turns,
        clock=manual_clock,
    )


@pytest.fixture
def client(
    test_settings: BackendSettings,
    session_store: InMemorySessionStore,
) -> TestClient:
    app = create_app(settings=test_settings, session_store=session_store)
    with TestClient(app) as test_client:
        yield test_client
