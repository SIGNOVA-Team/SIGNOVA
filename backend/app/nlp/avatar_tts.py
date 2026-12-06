"""Stable, engine-agnostic 3D Avatar and TTS handoff contracts."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, model_validator

from backend.app.schemas.common import SignLanguage, SpokenLanguage


class AvatarValidationStatus(StrEnum):
    """Validation outcome for Avatar playback eligibility."""

    PLAYABLE_VERIFIED = "playable_verified"
    PARTIAL_MISSING_ASSETS = "partial_missing_assets"
    UNAVAILABLE_NO_VERIFIED_SIGNS = "unavailable_no_verified_signs"
    INVALID_UNVERIFIED_SIGNS = "invalid_unverified_signs"


class NonManualInstruction(BaseModel):
    """Abstract linguistic non-manual markers (no skeletal/joint coordinates)."""

    model_config = ConfigDict(extra="forbid")

    eyebrow_cue: str | None = None
    head_cue: str | None = None
    negation_headshake: bool = False
    question_brow_cue: bool = False


class AvatarSignUnit(BaseModel):
    """Single ordered sign unit in an implementation-independent 3D Avatar sequence."""

    model_config = ConfigDict(extra="forbid")

    order_index: int = Field(ge=0)
    concept_id: str | None = None
    gloss: str
    sign_asset_id: str | None = None
    is_verified_asset: bool = False
    duration_hint_ms: int = Field(default=800, ge=100, le=10000)
    start_ms: int = Field(default=0, ge=0)
    end_ms: int = Field(default=800, ge=0)
    non_manual_instructions: NonManualInstruction | None = None
    source_tokens: list[str] = Field(default_factory=list)


class AvatarPayload(BaseModel):
    """Three.js-independent Avatar handoff IR strictly gating playback on verified sign assets."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = "1.0.0"
    sequence_id: str
    sign_language: SignLanguage
    grammar_template_applied: str
    sign_units: list[AvatarSignUnit] = Field(default_factory=list)
    missing_asset_concepts: list[str] = Field(default_factory=list)
    unsupported_concepts: list[str] = Field(default_factory=list)
    alternatives: list[str] = Field(default_factory=list)
    sequence_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    limitations: list[str] = Field(default_factory=list)
    playable: bool = False
    validation_status: AvatarValidationStatus = (
        AvatarValidationStatus.UNAVAILABLE_NO_VERIFIED_SIGNS
    )

    @model_validator(mode="after")
    def _enforce_no_unverified_playback(self) -> AvatarPayload:
        if self.playable:
            if not self.sign_units:
                raise ValueError("AvatarPayload cannot be playable=True with empty sign_units.")
            if self.missing_asset_concepts or self.unsupported_concepts:
                raise ValueError(
                    "AvatarPayload cannot be playable=True when missing or unsupported concepts exist."
                )
            for unit in self.sign_units:
                if not unit.is_verified_asset or not unit.sign_asset_id:
                    raise ValueError(
                        "Unverified or asset-less sign unit cannot be marked playable=True."
                    )
        return self


class TTSHandoffPayload(BaseModel):
    """Speech-engine-agnostic Text-to-Speech handoff contract."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = "1.0.0"
    final_text: str | None = None
    locale: SpokenLanguage
    voice_style_hint: str | None = None
    sentence_segments: list[str] = Field(default_factory=list)
    pronunciation_metadata: dict[str, str] | None = None
    translation_status: str
    speakable: bool = False

    @model_validator(mode="after")
    def _enforce_speakable_honesty(self) -> TTSHandoffPayload:
        if self.speakable and (not self.final_text or not self.final_text.strip()):
            raise ValueError("TTSHandoffPayload cannot set speakable=True without final_text.")
        return self
