"""Validation and uncertainty-preservation boundary for external CV predictions."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from backend.app.errors import LanguageBoundaryError
from backend.app.schemas.common import SignLanguage
from backend.app.schemas.cv import (
    CalibrationStatus,
    CVPredictionEvent,
    PredictionStatus,
)


class CVBoundaryEvaluation(BaseModel):
    """Normalized boundary evaluation passed to downstream translation pipelines."""

    model_config = ConfigDict(extra="forbid")

    event: CVPredictionEvent
    effective_status: PredictionStatus
    confirmed: bool
    requires_confirmation: bool
    allow_nlp: bool
    allow_tts: bool
    is_research_only: bool = False
    normalized_glosses: list[str] = Field(default_factory=list)
    missing_gloss: bool = False
    reasons: list[str] = Field(default_factory=list)


class CVBoundaryService:
    """Enforces CV contract invariants, ADR-001 isolation, and uncertainty preservation."""

    def __init__(
        self,
        *,
        acceptance_threshold: float = 0.70,
        allow_arsl_research: bool = True,
    ) -> None:
        if not 0.0 <= acceptance_threshold <= 1.0:
            raise ValueError("acceptance_threshold must be between 0.0 and 1.0.")
        self.acceptance_threshold = acceptance_threshold
        self.allow_arsl_research = allow_arsl_research

    def evaluate(
        self,
        event: CVPredictionEvent,
        *,
        expected_sign_language: SignLanguage | None = None,
    ) -> CVBoundaryEvaluation:
        """Evaluate a validated CVPredictionEvent without promoting uncalibrated outputs."""
        if event.sign_language == SignLanguage.ARSL and not self.allow_arsl_research:
            raise LanguageBoundaryError(
                "ArSL research predictions are disabled in this configuration.",
                details={"sign_language": event.sign_language.value},
            )

        if expected_sign_language is not None and event.sign_language != expected_sign_language:
            raise LanguageBoundaryError(
                (
                    f"Sign language mismatch: session expects '{expected_sign_language.value}' "
                    f"but CV boundary received '{event.sign_language.value}'."
                ),
                details={
                    "expected_sign_language": expected_sign_language.value,
                    "received_sign_language": event.sign_language.value,
                },
            )

        normalized_glosses = [" ".join(item.gloss.split()) for item in event.glosses]
        normalized_glosses = [gloss for gloss in normalized_glosses if gloss]
        missing_gloss = len(normalized_glosses) == 0

        if event.status == PredictionStatus.REJECTED:
            reasons = list(event.quality_flags)
            if event.rejection_reason and event.rejection_reason not in reasons:
                reasons.append(event.rejection_reason)
            return CVBoundaryEvaluation(
                event=event,
                effective_status=PredictionStatus.REJECTED,
                confirmed=False,
                requires_confirmation=False,
                allow_nlp=False,
                allow_tts=False,
                is_research_only=event.is_research_only,
                normalized_glosses=[],
                missing_gloss=missing_gloss,
                reasons=reasons,
            )

        reasons: list[str] = list(event.quality_flags)

        # Single authoritative policy gate: uncalibrated predictions must NEVER be accepted.
        if event.calibration_status != CalibrationStatus.CALIBRATED:
            if "UNCALIBRATED_MODEL" not in reasons:
                reasons.append("UNCALIBRATED_MODEL")
            if missing_gloss and "MISSING_GLOSS" not in reasons:
                reasons.append("MISSING_GLOSS")
            return CVBoundaryEvaluation(
                event=event,
                effective_status=PredictionStatus.UNCERTAIN,
                confirmed=False,
                requires_confirmation=True,
                allow_nlp=False,
                allow_tts=False,
                is_research_only=event.is_research_only,
                normalized_glosses=normalized_glosses,
                missing_gloss=missing_gloss,
                reasons=reasons,
            )

        if missing_gloss:
            if "MISSING_GLOSS" not in reasons:
                reasons.append("MISSING_GLOSS")
            return CVBoundaryEvaluation(
                event=event,
                effective_status=PredictionStatus.UNCERTAIN,
                confirmed=False,
                requires_confirmation=True,
                allow_nlp=False,
                allow_tts=False,
                is_research_only=event.is_research_only,
                normalized_glosses=[],
                missing_gloss=True,
                reasons=reasons,
            )

        below_threshold = event.confidence < self.acceptance_threshold or any(
            gloss.confidence < self.acceptance_threshold for gloss in event.glosses
        )
        if event.status == PredictionStatus.UNCERTAIN or below_threshold:
            if below_threshold and "LOW_CONFIDENCE" not in reasons:
                reasons.append("LOW_CONFIDENCE")
            return CVBoundaryEvaluation(
                event=event,
                effective_status=PredictionStatus.UNCERTAIN,
                confirmed=False,
                requires_confirmation=True,
                allow_nlp=False,
                allow_tts=False,
                is_research_only=event.is_research_only,
                normalized_glosses=normalized_glosses,
                missing_gloss=False,
                reasons=reasons,
            )

        is_production_eligible = not event.is_research_only
        return CVBoundaryEvaluation(
            event=event,
            effective_status=PredictionStatus.ACCEPTED,
            confirmed=True,
            requires_confirmation=False,
            allow_nlp=is_production_eligible,
            allow_tts=is_production_eligible,
            is_research_only=event.is_research_only,
            normalized_glosses=normalized_glosses,
            missing_gloss=False,
            reasons=reasons,
        )
