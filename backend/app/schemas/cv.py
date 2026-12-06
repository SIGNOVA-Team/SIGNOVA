"""Pydantic v2 contracts for the Computer Vision Integration Boundary."""

from __future__ import annotations

import math
from enum import StrEnum
from typing import Annotated

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from backend.app.schemas.common import SignLanguage

FORBIDDEN_ESL_DATASET_MARKERS = ("arabsign", "karsl", "isharah", "arsl")


def _reject_bool(value: object) -> object:
    if isinstance(value, bool):
        raise ValueError("Confidence must be a finite float between 0.0 and 1.0, not bool.")
    return value


UnitConfidence = Annotated[float, BeforeValidator(_reject_bool)]


class PredictionStatus(StrEnum):
    """Outcome state emitted across the CV Integration Boundary."""

    ACCEPTED = "accepted"
    UNCERTAIN = "uncertain"
    REJECTED = "rejected"


class CalibrationStatus(StrEnum):
    """Model probability calibration state."""

    CALIBRATED = "calibrated"
    UNCALIBRATED = "uncalibrated"
    UNKNOWN = "unknown"


def _validate_unit_confidence(value: float) -> float:
    if isinstance(value, bool):
        raise ValueError("Confidence must be a finite float between 0.0 and 1.0, not bool.")
    if not math.isfinite(value) or value < 0.0 or value > 1.0:
        raise ValueError("Confidence must be a finite float between 0.0 and 1.0.")
    return float(value)


def _validate_non_blank(value: str, field_name: str, *, preserve_raw: bool = False) -> str:
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{field_name} must not be empty or whitespace.")
    return value if preserve_raw else cleaned


class GlossCandidate(BaseModel):
    """Alternative ranked gloss hypothesis."""

    model_config = ConfigDict(extra="forbid")

    gloss: str
    confidence: UnitConfidence

    @field_validator("gloss")
    @classmethod
    def _check_gloss(cls, value: str) -> str:
        return _validate_non_blank(value, "gloss", preserve_raw=True)

    @field_validator("confidence")
    @classmethod
    def _check_confidence(cls, value: float) -> float:
        return _validate_unit_confidence(value)


class GlossPrediction(BaseModel):
    """Single recognized sign gloss with per-gloss confidence and timing."""

    model_config = ConfigDict(extra="forbid")

    gloss: str
    confidence: UnitConfidence
    start_ms: int | None = Field(default=None, ge=0)
    end_ms: int | None = Field(default=None, ge=0)
    top_k: list[GlossCandidate] = Field(default_factory=list)

    @field_validator("gloss")
    @classmethod
    def _check_gloss(cls, value: str) -> str:
        return _validate_non_blank(value, "gloss", preserve_raw=True)

    @field_validator("confidence")
    @classmethod
    def _check_confidence(cls, value: float) -> float:
        return _validate_unit_confidence(value)

    @model_validator(mode="after")
    def _check_time_range(self) -> GlossPrediction:
        if self.start_ms is not None and self.end_ms is not None and self.end_ms < self.start_ms:
            raise ValueError("end_ms must be greater than or equal to start_ms.")
        return self


class CVPredictionEvent(BaseModel):
    """Canonical input contract received by Backend Core from the CV boundary."""

    model_config = ConfigDict(extra="forbid")

    request_id: str
    session_id: str
    timestamp_ms: int = Field(ge=0)
    window_start_ms: int | None = Field(default=None, ge=0)
    window_end_ms: int | None = Field(default=None, ge=0)

    sign_language: SignLanguage
    is_research_only: bool = False
    status: PredictionStatus
    confidence: UnitConfidence

    model_id: str
    model_version: str
    calibration_status: CalibrationStatus
    calibration_version: str | None = None
    vocabulary_version: str
    preprocessing_version: str

    glosses: list[GlossPrediction] = Field(default_factory=list)
    quality_flags: list[str] = Field(default_factory=list)
    rejection_reason: str | None = None
    source_dataset: str | None = None

    @field_validator(
        "request_id",
        "session_id",
        "model_id",
        "model_version",
        "vocabulary_version",
        "preprocessing_version",
    )
    @classmethod
    def _check_required_identifiers(cls, value: str, info: object) -> str:
        field_name = getattr(info, "field_name", "identifier")
        return _validate_non_blank(value, str(field_name))

    @field_validator("confidence")
    @classmethod
    def _check_confidence(cls, value: float) -> float:
        return _validate_unit_confidence(value)

    @model_validator(mode="after")
    def _validate_cv_contract_invariants(self) -> CVPredictionEvent:
        if (
            self.window_start_ms is not None
            and self.window_end_ms is not None
            and self.window_end_ms < self.window_start_ms
        ):
            raise ValueError("window_end_ms must be greater than or equal to window_start_ms.")

        if self.sign_language == SignLanguage.ARSL and not self.is_research_only:
            raise ValueError(
                "ArSL CV predictions must set is_research_only=True and remain isolated from ESL."
            )

        if self.sign_language == SignLanguage.ESL and self.source_dataset:
            lowered = self.source_dataset.lower()
            if any(marker in lowered for marker in FORBIDDEN_ESL_DATASET_MARKERS):
                raise ValueError(
                    "ArSL datasets (ArabSign, KArSL, Isharah-500) cannot be tagged as ESL."
                )

        if (
            self.status == PredictionStatus.REJECTED
            and not self.rejection_reason
            and not self.quality_flags
        ):
            raise ValueError(
                "Rejected CV predictions must include a rejection_reason or quality_flags."
            )

        return self
