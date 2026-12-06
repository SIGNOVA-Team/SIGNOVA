"""Pydantic v2 contracts for Translation Requests and Responses (Step 06 contract layer)."""

from __future__ import annotations

import math
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from backend.app.schemas.common import LanguagePair, TranslationDirection
from backend.app.schemas.cv import CVPredictionEvent


class TranslationProviderStatus(StrEnum):
    """Explicit translation and provider readiness status (no silent fake outputs)."""

    NOT_CONFIGURED = "not_configured"
    UNAVAILABLE = "unavailable"
    NEEDS_CONFIRMATION = "needs_confirmation"
    UNINTERPRETABLE = "uninterpretable"
    TRANSLATED = "translated"


class TranslationRequest(BaseModel):
    """Canonical translation request supporting both bidirectional directions."""

    model_config = ConfigDict(extra="forbid")

    request_id: str = Field(min_length=1)
    session_id: str = Field(min_length=1)
    direction: TranslationDirection
    language_pair: LanguagePair
    cv_prediction: CVPredictionEvent | None = None
    source_text: str | None = None

    @field_validator("request_id", "session_id")
    @classmethod
    def _check_non_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Identifier must not be blank.")
        return cleaned

    @model_validator(mode="after")
    def _validate_direction_inputs(self) -> TranslationRequest:
        if self.direction == TranslationDirection.SIGN_TO_SPEECH:
            if self.cv_prediction is None:
                raise ValueError("sign_to_speech requests require cv_prediction.")
            if self.cv_prediction.sign_language != self.language_pair.sign_language:
                raise ValueError(
                    "cv_prediction.sign_language must match language_pair.sign_language."
                )
        elif not self.source_text or not self.source_text.strip():
            raise ValueError("speech_to_sign requests require non-empty source_text.")
        return self


class TranslationResponse(BaseModel):
    """Canonical translation response preserving uncertainty and unavailable states."""

    model_config = ConfigDict(extra="forbid")

    request_id: str
    session_id: str
    direction: TranslationDirection
    language_pair: LanguagePair
    status: TranslationProviderStatus = TranslationProviderStatus.NOT_CONFIGURED
    confirmed: bool = False
    requires_user_confirmation: bool = False
    translated_text: str | None = None
    normalized_glosses: list[str] = Field(default_factory=list)
    missing_tokens: list[str] = Field(default_factory=list)
    unsupported_concept_ids: list[str] = Field(default_factory=list)
    confidence: float | None = None
    model_version: str | None = None
    uncertainty_reason: str | None = None
    detail: str | None = None

    @field_validator("confidence")
    @classmethod
    def _check_optional_confidence(cls, value: float | None) -> float | None:
        if value is not None and (not math.isfinite(value) or value < 0.0 or value > 1.0):
            raise ValueError("confidence must be a finite float between 0.0 and 1.0.")
        return value

    @model_validator(mode="after")
    def _check_translation_honesty(self) -> TranslationResponse:
        if self.status == TranslationProviderStatus.TRANSLATED:
            if not self.confirmed:
                raise ValueError("translated responses must set confirmed=True.")
            if not self.translated_text or not self.translated_text.strip():
                raise ValueError("translated responses require non-empty translated_text.")
            if self.requires_user_confirmation:
                raise ValueError("translated responses cannot set requires_user_confirmation=True.")
            return self

        if self.confirmed:
            raise ValueError(f"status='{self.status.value}' responses cannot set confirmed=True.")

        if self.status in (
            TranslationProviderStatus.NOT_CONFIGURED,
            TranslationProviderStatus.UNAVAILABLE,
            TranslationProviderStatus.UNINTERPRETABLE,
        ):
            if self.translated_text is not None:
                raise ValueError(
                    f"status='{self.status.value}' responses must not contain translated_text."
                )

        return self
