"""Output validation and mandatory semantic-grounding interfaces for NLP generation.

LIMITATION NOTICE:
1. ``NLPProviderResult.supported_concept_ids`` is provider-reported metadata, NOT
   independent semantic evidence.
2. Syntactic checks (script distribution, ASCII/Eastern Arabic digit matching, and
   metadata subset checks) cannot guarantee hallucination-free generation; they do not
   verify polarity, semantic roles, or ungrounded entity names.
3. Independent semantic grounding via ``SemanticGroundingVerifier`` is mandatory
   before any translation can be marked ``confirmed=True``. When no verifier is
   configured, ``UnconfiguredGroundingVerifier`` fails closed.
"""

from __future__ import annotations

import re
from enum import StrEnum
from typing import Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

from backend.app.nlp.avatar_tts import AvatarPayload, AvatarValidationStatus, TTSHandoffPayload
from backend.app.nlp.evidence import GlossEvidenceEntry
from backend.app.nlp.provider import NLPGenerationStatus, NLPProviderResult
from backend.app.schemas.common import SpokenLanguage
from backend.app.schemas.session import ContextTurn
from backend.app.schemas.system import ComponentReadiness, ComponentStatus


class NLPResultStatus(StrEnum):
    """Canonical result statuses for extended NLP v1 endpoints."""

    SUCCESS = "SUCCESS"
    PARTIAL = "PARTIAL"
    UNCERTAIN = "UNCERTAIN"
    UNSUPPORTED = "UNSUPPORTED"
    NOT_CONFIGURED = "NOT_CONFIGURED"
    INVALID_INPUT = "INVALID_INPUT"
    PROVIDER_ERROR = "PROVIDER_ERROR"


class SeparatedConfidenceReport(BaseModel):
    """Explicitly keeps CV model confidence, lexical evidence, grounding, and release apart."""

    model_config = ConfigDict(extra="forbid")

    model_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    lexical_match_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    evidence_support_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    semantic_validation_status: str = "unverified"
    final_release_status: str = "unapproved_until_verified_dataset_and_human_signoff"
    calibration_note: str = "LLM likelihood is never reported as calibrated confidence."


_ARABIC_LETTER_RE = re.compile(r"[\u0621-\u064a\u066e-\u06d3]")
_LATIN_LETTER_RE = re.compile(r"[A-Za-z]")
_DIGIT_RE = re.compile(r"\d+")
_ARABIC_DIGIT_TRANS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")


def normalize_digits(text: str) -> str:
    """Normalize Eastern Arabic and Extended Arabic-Indic digits to ASCII digits."""
    return text.translate(_ARABIC_DIGIT_TRANS)


class GroundingVerdict(BaseModel):
    """Result from an independent semantic-grounding / entailment verifier."""

    model_config = ConfigDict(extra="forbid")

    grounded: bool
    reason: str | None = None
    unsupported_claims: list[str] = Field(default_factory=list)


@runtime_checkable
class SemanticGroundingVerifier(Protocol):
    """Mandatory interface for independent NLI / entailment verification."""

    @property
    def verifier_id(self) -> str: ...

    @property
    def is_test_fixture(self) -> bool: ...

    @property
    def timeout_seconds(self) -> float: ...

    async def health(self) -> ComponentReadiness: ...

    async def verify(
        self,
        *,
        generated_text: str,
        semantic_evidence: list[GlossEvidenceEntry],
        context_history: list[ContextTurn],
        target_spoken_language: SpokenLanguage,
    ) -> GroundingVerdict: ...


class UnconfiguredGroundingVerifier:
    """Default fail-closed verifier used until an independent NLI verifier is configured."""

    @property
    def verifier_id(self) -> str:
        return "unconfigured_grounding_verifier"

    @property
    def is_test_fixture(self) -> bool:
        return False

    @property
    def timeout_seconds(self) -> float:
        return 1.0

    async def health(self) -> ComponentReadiness:
        return ComponentReadiness(
            status=ComponentStatus.NOT_CONFIGURED,
            detail="No independent semantic grounding verifier configured (fails closed).",
        )

    async def verify(
        self,
        *,
        generated_text: str,
        semantic_evidence: list[GlossEvidenceEntry],
        context_history: list[ContextTurn],
        target_spoken_language: SpokenLanguage,
    ) -> GroundingVerdict:
        _ = (generated_text, semantic_evidence, context_history, target_spoken_language)
        return GroundingVerdict(
            grounded=False,
            reason="semantic_grounding_verifier_not_configured",
            unsupported_claims=[],
        )


class OutputValidationResult(BaseModel):
    """Structured verdict from TranslationOutputValidator."""

    model_config = ConfigDict(extra="forbid")

    valid: bool
    rejection_reason: str | None = None
    unsupported_concept_ids: list[str] = Field(default_factory=list)
    validated_text: str | None = None


def _script_check_passed(cleaned_text: str, target_spoken_language: SpokenLanguage) -> str | None:
    arabic_letters = _ARABIC_LETTER_RE.findall(cleaned_text)
    latin_letters = _LATIN_LETTER_RE.findall(cleaned_text)
    total_alpha = len(arabic_letters) + len(latin_letters)
    if total_alpha == 0:
        return "no_alphabetic_content"

    words = cleaned_text.split()
    arabic_words = sum(1 for word in words if _ARABIC_LETTER_RE.search(word))
    latin_words = sum(
        1 for word in words if _LATIN_LETTER_RE.search(word) and not _ARABIC_LETTER_RE.search(word)
    )

    if target_spoken_language in (SpokenLanguage.AR_EG, SpokenLanguage.AR_MSA):
        arabic_ratio = len(arabic_letters) / total_alpha
        if len(arabic_letters) < 2 or arabic_words == 0:
            return "target_arabic_script_insufficient"
        if arabic_ratio < 0.35 and not (arabic_words >= 2 and arabic_words >= latin_words):
            return "target_arabic_script_insufficient"
        return None

    if target_spoken_language == SpokenLanguage.EN:
        latin_ratio = len(latin_letters) / total_alpha
        if len(latin_letters) < 2 or latin_words == 0:
            return "target_english_script_insufficient"
        if latin_ratio < 0.50 or latin_words < arabic_words:
            return "target_english_script_mismatch"
        return None

    return None


class TranslationOutputValidator:
    """Syntactic/structural guardrail for NLP output (not full semantic grounding)."""

    def validate(
        self,
        result: NLPProviderResult,
        *,
        semantic_evidence: list[GlossEvidenceEntry],
        target_spoken_language: SpokenLanguage,
        context_history: list[ContextTurn] | None = None,
    ) -> OutputValidationResult:
        """Validate provider output against evidence metadata, script rules, and digits."""
        if result.status != NLPGenerationStatus.TRANSLATED:
            return OutputValidationResult(
                valid=False,
                rejection_reason=f"provider_status_{result.status.value}",
            )

        cleaned_text = (result.generated_text or "").strip()
        if not cleaned_text:
            return OutputValidationResult(
                valid=False,
                rejection_reason="empty_generated_text",
            )

        allowed_concepts = {entry.concept.concept_id for entry in semantic_evidence}
        reported_concepts = set(result.supported_concept_ids)
        if not reported_concepts:
            return OutputValidationResult(
                valid=False,
                rejection_reason="missing_supported_concept_ids",
            )

        unsupported = sorted(reported_concepts - allowed_concepts)
        if unsupported:
            return OutputValidationResult(
                valid=False,
                rejection_reason="unsupported_concept_detected",
                unsupported_concept_ids=unsupported,
            )

        script_error = _script_check_passed(cleaned_text, target_spoken_language)
        if script_error is not None:
            return OutputValidationResult(
                valid=False,
                rejection_reason=script_error,
            )

        allowed_digits: set[str] = set()
        for entry in semantic_evidence:
            allowed_digits.update(_DIGIT_RE.findall(normalize_digits(entry.normalized_gloss)))
            for meaning in entry.meanings:
                if meaning.spoken_language == target_spoken_language:
                    allowed_digits.update(_DIGIT_RE.findall(normalize_digits(meaning.meaning_text)))

        for turn in context_history or []:
            if not turn.confirmed:
                continue
            for gloss in turn.glosses:
                allowed_digits.update(_DIGIT_RE.findall(normalize_digits(gloss)))
            if turn.text:
                allowed_digits.update(_DIGIT_RE.findall(normalize_digits(turn.text)))

        output_digits = set(_DIGIT_RE.findall(normalize_digits(cleaned_text)))
        if output_digits - allowed_digits:
            return OutputValidationResult(
                valid=False,
                rejection_reason="unsupported_numeric_hallucination",
            )

        return OutputValidationResult(
            valid=True,
            validated_text=cleaned_text,
        )


class AvatarPayloadValidator:
    """Enforces that unverified signs or missing assets cannot produce playable Avatar output."""

    def validate(self, payload: AvatarPayload) -> tuple[bool, str | None]:
        if payload.playable:
            if not payload.sign_units:
                return False, "empty_sign_units"
            if payload.missing_asset_concepts or payload.unsupported_concepts:
                return False, "missing_or_unsupported_concepts_present"
            for unit in payload.sign_units:
                if not unit.is_verified_asset or not unit.sign_asset_id:
                    return False, "unverified_sign_asset_cannot_be_playable"
        if (
            payload.validation_status == AvatarValidationStatus.PLAYABLE_VERIFIED
            and not payload.playable
        ):
            return False, "playable_verified_must_set_playable_true"
        return True, None


class TTSHandoffValidator:
    """Enforces honest TTS handoff contract without implementing physical audio synthesis."""

    def validate(self, payload: TTSHandoffPayload) -> tuple[bool, str | None]:
        if payload.speakable and (not payload.final_text or not payload.final_text.strip()):
            return False, "speakable_payload_missing_final_text"
        if payload.pronunciation_metadata and not payload.speakable:
            return False, "unverified_pronunciation_metadata_when_unspeakable"
        return True, None
