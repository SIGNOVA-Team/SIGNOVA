"""Canonical CV-to-NLP prediction adapters and legacy CV tensor boundary guards.

Does NOT modify CV-owned code (`ml/`, `isharah500/`, `karsl/`, `wlasl/`).
Enforces strict KArSL isolation so uncertain/research_candidate outputs never silently
enter the ESL translation track.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from backend.app.errors import CVPayloadValidationError, LanguageBoundaryError
from backend.app.nlp.gloss_processing import NonManualSignalMetadata
from backend.app.schemas.common import SignLanguage
from backend.app.schemas.cv import (
    CalibrationStatus,
    CVPredictionEvent,
    GlossPrediction,
    PredictionStatus,
    UnitConfidence,
)


class CanonicalCVPredictionInput(BaseModel):
    """Canonical CV-to-NLP linguistic input contract supporting NMS and sequence provenance."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = "1.0.0"
    request_id: str = Field(min_length=1)
    session_id: str = Field(min_length=1)
    sequence_id: str = Field(min_length=1)
    timestamp_ms: int = Field(default=0, ge=0)
    sign_language: SignLanguage
    is_research_only: bool = False
    glosses: list[GlossPrediction] = Field(default_factory=list)
    confidence: UnitConfidence
    status: PredictionStatus
    calibration_status: CalibrationStatus
    calibration_version: str | None = None
    non_manual_metadata: NonManualSignalMetadata | None = None
    model_id: str = Field(min_length=1)
    model_version: str = Field(min_length=1)
    vocabulary_version: str = Field(default="unknown", min_length=1)
    preprocessing_version: str = Field(default="unknown", min_length=1)
    quality_flags: list[str] = Field(default_factory=list)
    rejection_reason: str | None = None
    source_dataset: str | None = None

    @model_validator(mode="after")
    def _validate_canon_boundaries(self) -> CanonicalCVPredictionInput:
        if self.sign_language == SignLanguage.ARSL and not self.is_research_only:
            raise LanguageBoundaryError(
                "ArSL predictions must set is_research_only=True per ADR-001.",
                details={"sign_language": self.sign_language.value},
            )
        return self

    def to_cv_prediction_event(self) -> CVPredictionEvent:
        """Convert to hardened CVPredictionEvent consumed by CVBoundaryService."""
        return CVPredictionEvent(
            request_id=self.request_id,
            session_id=self.session_id,
            timestamp_ms=self.timestamp_ms,
            sign_language=self.sign_language,
            is_research_only=self.is_research_only,
            status=self.status,
            confidence=self.confidence,
            model_id=self.model_id,
            model_version=self.model_version,
            calibration_status=self.calibration_status,
            calibration_version=self.calibration_version,
            vocabulary_version=self.vocabulary_version,
            preprocessing_version=self.preprocessing_version,
            glosses=self.glosses,
            quality_flags=self.quality_flags,
            rejection_reason=self.rejection_reason,
            source_dataset=self.source_dataset,
        )


class KArSLResearchCandidateAdapterResult(BaseModel):
    """Read-only research preview adapter output for KArSL-502 (confirmed always False)."""

    model_config = ConfigDict(extra="forbid")

    status: str = "research_candidate"
    confirmed: bool = False
    sign_language: SignLanguage = SignLanguage.ARSL
    is_research_only: bool = True
    candidate_label: str
    candidate_label_arabic: str | None = None
    confidence: UnitConfidence
    model_version: str
    calibration_version: str | None = None
    esl_eligible: bool = False
    detail: str = "KArSL research candidate only; never usable as verified ESL translation."


def reject_raw_tensor_payload(payload: Mapping[str, Any]) -> None:
    """Reject raw CV tensor arrays ((T,126), (T,2,63), (32,150)) at the NLP contract boundary."""
    forbidden_keys = {"keypoints", "features", "landmarks", "raw_tensor", "pose_bytes"}
    present = sorted(forbidden_keys & set(payload.keys()))
    if present:
        raise CVPayloadValidationError(
            "Raw CV tensor/keypoint arrays must not be passed directly into NLP generation; "
            "run CV sign recognition first and submit recognized linguistic gloss outputs.",
            details={"forbidden_raw_fields": present},
        )


def adapt_karsl_research_candidate(
    karsl_preview: Mapping[str, Any],
) -> KArSLResearchCandidateAdapterResult:
    """Wrap KArSL `as_research_candidate` output cleanly with confirmed=False and ESL isolation."""
    if not isinstance(karsl_preview, Mapping):
        raise CVPayloadValidationError("KArSL preview payload must be a mapping.")
    status = karsl_preview.get("status")
    if status not in ("research_candidate", "uncertain"):
        raise CVPayloadValidationError(
            "KArSL preview adapter only accepts status='research_candidate' or 'uncertain'."
        )
    if karsl_preview.get("confirmed") is True:
        raise CVPayloadValidationError(
            "KArSL research candidate must never claim confirmed=True."
        )
    cand = karsl_preview.get("candidate")
    if not isinstance(cand, Mapping) or "label" not in cand:
        raise CVPayloadValidationError("KArSL preview missing candidate.label.")
    return KArSLResearchCandidateAdapterResult(
        status="research_candidate",
        confirmed=False,
        sign_language=SignLanguage.ARSL,
        is_research_only=True,
        candidate_label=str(cand["label"]),
        candidate_label_arabic=str(cand["label_arabic"]) if cand.get("label_arabic") else None,
        confidence=float(karsl_preview.get("confidence", 0.0)),
        model_version=str(karsl_preview.get("model_version", "karsl-502")),
        calibration_version=(
            str(karsl_preview["calibration_version"])
            if karsl_preview.get("calibration_version")
            else None
        ),
        esl_eligible=False,
    )
