"""Dedicated gloss sequence processing preserving repetition, timing, alternatives, and NMS."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from backend.app.nlp.evidence import EvidenceRegistry
from backend.app.nlp.normalization import (
    GlossNormalizer,
    NormalizedGlossToken,
    normalize_gloss_text,
)
from backend.app.schemas.common import SignLanguage, SpokenLanguage
from backend.app.schemas.cv import CVPredictionEvent


class NonManualSignalMetadata(BaseModel):
    """Optional CV-supplied non-manual signal metadata accompanying sign tokens."""

    model_config = ConfigDict(extra="forbid")

    eyebrows: str | None = None
    head_movement: str | None = None
    mouth_pattern: str | None = None
    eye_gaze: str | None = None
    body_lean: str | None = None
    negation_cue: bool = False
    question_cue: bool = False


class ProcessedGlossUnit(BaseModel):
    """Enriched gloss unit keeping original prediction trace, alternatives, repetition, and flags."""

    model_config = ConfigDict(extra="forbid")

    index: int = Field(ge=0)
    token: NormalizedGlossToken
    alternative_lookup_keys: list[str] = Field(default_factory=list)
    repetition_count: int = Field(default=1, ge=1)
    is_repeated_occurrence: bool = False
    repetition_preserved: bool = True
    meets_confidence_threshold: bool = True
    is_known_vocabulary: bool | None = None
    vocabulary_state: str | None = None
    non_manual_metadata: NonManualSignalMetadata | None = None


class ProcessedGlossSequence(BaseModel):
    """Structured output from GlossProcessor preserving full CV source traceability."""

    model_config = ConfigDict(extra="forbid")

    request_id: str | None = None
    session_id: str | None = None
    model_id: str | None = None
    model_version: str | None = None
    sign_language: SignLanguage
    is_research_only: bool = False
    is_continuous_sequence: bool = False
    units: list[ProcessedGlossUnit] = Field(default_factory=list)
    normalized_tokens: list[NormalizedGlossToken] = Field(default_factory=list)
    unknown_tokens: list[str] = Field(default_factory=list)
    low_confidence_tokens: list[str] = Field(default_factory=list)
    malformed_tokens: list[str] = Field(default_factory=list)
    repetition_run_count: int = Field(default=0, ge=0)
    sequence_integrity_warnings: list[str] = Field(default_factory=list)
    is_valid_sequence: bool = True


class GlossProcessor:
    """Validates, enriches, and preserves gloss sequence integrity without guessing unknowns."""

    def __init__(
        self,
        *,
        normalizer: GlossNormalizer | None = None,
        confidence_threshold: float = 0.70,
    ) -> None:
        if not 0.0 <= confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must be between 0.0 and 1.0.")
        self.normalizer = normalizer or GlossNormalizer()
        self.confidence_threshold = confidence_threshold

    def process_event(
        self,
        event: CVPredictionEvent,
        *,
        expected_sign_language: SignLanguage | None = None,
        evidence_registry: EvidenceRegistry | None = None,
        target_spoken_language: SpokenLanguage | None = None,
        allow_arsl_research: bool = False,
        non_manual_metadata: NonManualSignalMetadata | None = None,
    ) -> ProcessedGlossSequence:
        """Process a CVPredictionEvent without collapsing repetitions or guessing unknown glosses."""
        norm_res = self.normalizer.normalize_event(
            event,
            expected_sign_language=expected_sign_language,
        )
        tokens = norm_res.tokens

        units: list[ProcessedGlossUnit] = []
        unknown_tokens: list[str] = []
        low_conf_tokens: list[str] = []
        warnings: list[str] = []

        # Validate temporal monotonicity across adjacent gloss intervals when timestamps exist.
        prev_start: int | None = None
        prev_end: int | None = None
        for tok in tokens:
            if tok.start_ms is not None:
                if prev_start is not None and tok.start_ms < prev_start:
                    warnings.append("non_monotonic_gloss_start_timestamps")
                if prev_end is not None and tok.start_ms < prev_end:
                    warnings.append("overlapping_gloss_timestamps")
                prev_start = tok.start_ms
            if tok.end_ms is not None:
                prev_end = tok.end_ms

        # Count consecutive repetitions without deleting them (repetition can mark plurality/aspect).
        prev_key: str | None = None
        run_length = 0
        repetition_runs = 0
        for tok in tokens:
            if tok.lookup_key == prev_key:
                run_length += 1
                if run_length == 2:
                    repetition_runs += 1
            else:
                prev_key = tok.lookup_key
                run_length = 1

            alt_keys: list[str] = []
            for cand in tok.top_k:
                _, cand_key = normalize_gloss_text(cand.gloss, sign_language=event.sign_language)
                if cand_key:
                    alt_keys.append(cand_key)

            meets_conf = tok.confidence >= self.confidence_threshold
            if not meets_conf:
                low_conf_tokens.append(tok.normalized_gloss)

            is_known: bool | None = None
            vocab_state: str | None = None
            if evidence_registry is not None and target_spoken_language is not None:
                res = evidence_registry.resolve(
                    [tok],
                    sign_language=event.sign_language,
                    target_spoken_language=target_spoken_language,
                    allow_arsl_research=allow_arsl_research,
                )
                if res.has_verified_evidence_for_all:
                    is_known = True
                    vocab_state = "verified"
                elif res.unverified_glosses:
                    is_known = True
                    vocab_state = "unverified_or_candidate"
                    unknown_tokens.append(tok.normalized_gloss)
                else:
                    is_known = False
                    vocab_state = "unknown"
                    unknown_tokens.append(tok.normalized_gloss)

            units.append(
                ProcessedGlossUnit(
                    index=tok.index,
                    token=tok,
                    alternative_lookup_keys=alt_keys,
                    repetition_count=run_length,
                    is_repeated_occurrence=(run_length > 1),
                    repetition_preserved=True,
                    meets_confidence_threshold=meets_conf,
                    is_known_vocabulary=is_known,
                    vocabulary_state=vocab_state,
                    non_manual_metadata=non_manual_metadata,
                )
            )

        dedup_warnings = list(dict.fromkeys(warnings))
        return ProcessedGlossSequence(
            request_id=event.request_id,
            session_id=event.session_id,
            model_id=event.model_id,
            model_version=event.model_version,
            sign_language=event.sign_language,
            is_research_only=event.is_research_only,
            is_continuous_sequence=(len(tokens) > 1),
            units=units,
            normalized_tokens=tokens,
            unknown_tokens=unknown_tokens,
            low_confidence_tokens=low_conf_tokens,
            malformed_tokens=norm_res.malformed_tokens,
            repetition_run_count=repetition_runs,
            sequence_integrity_warnings=dedup_warnings,
            is_valid_sequence=(not norm_res.is_empty and len(norm_res.malformed_tokens) == 0),
        )
