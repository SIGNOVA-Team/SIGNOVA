"""Session-scoped context manager preventing cross-session leakage and ungrounded overrides."""

from __future__ import annotations

import re

from pydantic import BaseModel, ConfigDict, Field

from backend.app.schemas.common import LanguagePair
from backend.app.schemas.session import ContextTurn
from backend.app.sessions.store import SessionStore

_PRONOUN_REF_RE = re.compile(
    r"(?:\b(?:ده|دي|دول|هو|هي|هم|هنا|هناك|it|this|that|they|them|he|she)\b)",
    re.IGNORECASE,
)


class ContextResolutionResult(BaseModel):
    """Bounded context retrieval & disambiguation hints strictly scoped to one session."""

    model_config = ConfigDict(extra="forbid")

    session_id: str | None = None
    context_enabled: bool = False
    turns_used: list[ContextTurn] = Field(default_factory=list)
    contains_ambiguous_reference: bool = False
    reference_candidates: list[str] = Field(default_factory=list)
    insufficient_context: bool = False
    clarification_needed_reason: str | None = None


class SessionContextManager:
    """Safely manages bounded session context over SessionStore with zero global leakage."""

    def __init__(self, session_store: SessionStore) -> None:
        self._store = session_store

    async def get_bounded_context(
        self,
        *,
        session_id: str | None,
        language_pair: LanguagePair,
        use_context: bool,
        max_turns: int = 5,
        source_text_or_glosses: str = "",
    ) -> ContextResolutionResult:
        """Return confirmed turns scoped strictly to session_id and matching language_pair."""
        if not use_context or not session_id:
            has_pronoun = bool(_PRONOUN_REF_RE.search(source_text_or_glosses))
            return ContextResolutionResult(
                session_id=session_id,
                context_enabled=False,
                turns_used=[],
                contains_ambiguous_reference=has_pronoun,
                insufficient_context=has_pronoun,
                clarification_needed_reason=(
                    "pronoun_or_anaphoric_reference_without_enabled_context"
                    if has_pronoun
                    else None
                ),
            )

        session = await self._store.get(session_id)
        if session.language_pair != language_pair:
            return ContextResolutionResult(
                session_id=session_id,
                context_enabled=True,
                turns_used=[],
                insufficient_context=True,
                clarification_needed_reason="session_language_pair_mismatch_prevents_context_use",
            )

        confirmed_turns = [
            turn
            for turn in session.context_history
            if turn.confirmed
            and turn.sign_language == language_pair.sign_language.value
            and turn.spoken_language == language_pair.spoken_language.value
        ]
        bounded = confirmed_turns[-max_turns:] if max_turns > 0 else []

        has_pronoun = bool(_PRONOUN_REF_RE.search(source_text_or_glosses))
        candidates: list[str] = []
        if bounded:
            last_turn = bounded[-1]
            if last_turn.text:
                candidates.append(last_turn.text)
            elif last_turn.glosses:
                candidates.append(" ".join(last_turn.glosses))

        insufficient = has_pronoun and len(candidates) == 0
        reason = (
            "ambiguous_reference_with_empty_session_history" if insufficient else None
        )

        return ContextResolutionResult(
            session_id=session_id,
            context_enabled=True,
            turns_used=bounded,
            contains_ambiguous_reference=has_pronoun,
            reference_candidates=candidates,
            insufficient_context=insufficient,
            clarification_needed_reason=reason,
        )

    async def clear_context(self, session_id: str) -> None:
        """Delete or reset session context cleanly when supported by underlying store."""
        session = await self._store.get(session_id)
        if hasattr(self._store, "_records"):
            # Ephemeral in-memory store: clear deque while preserving session record.
            records = getattr(self._store, "_records", {})
            if session.session_id in records:
                records[session.session_id].context_history.clear()
                return
        await self._store.delete(session_id)
