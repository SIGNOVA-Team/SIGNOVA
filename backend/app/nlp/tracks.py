"""Centralized language-track policy, direction validation, and uncertainty-aware detection."""

from __future__ import annotations

import re
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

from backend.app.errors import InvalidTranslationDirectionError, LanguageBoundaryError
from backend.app.schemas.common import (
    LanguagePair,
    SignLanguage,
    SpokenLanguage,
    TranslationDirection,
)

_ARABIC_CHAR_RE = re.compile(r"[\u0600-\u06ff]")
_LATIN_LETTER_RE = re.compile(r"[A-Za-z]")
_EGYPTIAN_DIALECT_HINT_RE = re.compile(
    r"\b(?:إزيك|ازيك|عايز|عاوز|عشان|علشان|إيه|ايه|فين|إمتى|امتى|مين|إزاي|ازاي|مفيش|كده|دلوقتي|أوي|اوي|بتاع|ممكن)\b"
)


class TrackTier(StrEnum):
    """Governance tier assigned to an official SIGNOVA language track."""

    PRIMARY_PRODUCTION = "primary_production"
    SECONDARY_PRODUCTION = "secondary_production"
    RESEARCH_ONLY = "research_only"


class SpokenOutputStyle(StrEnum):
    """Configurable spoken Arabic output style without switching underlying sign track."""

    DEFAULT = "default"
    EGYPTIAN_ARABIC = "ar-EG"
    MODERN_STANDARD_ARABIC = "ar-MSA"


class TrackRoutePolicy(BaseModel):
    """Metadata describing an explicit sign-to-spoken or spoken-to-sign route."""

    model_config = ConfigDict(extra="forbid")

    track_id: str
    sign_language: SignLanguage
    spoken_language: SpokenLanguage
    direction: TranslationDirection
    tier: TrackTier
    is_research_only: bool
    operational_by_default: bool
    description: str


class LanguageDetectionResult(BaseModel):
    """Explicitly uncertain automatic script/language detection result."""

    model_config = ConfigDict(extra="forbid")

    detected_language: SpokenLanguage | None = None
    detection_method: str
    confidence: float = Field(ge=0.0, le=1.0)
    is_guaranteed: bool = False
    is_mixed_script: bool = False
    uncertainty_reasons: list[str] = Field(default_factory=list)


class TrackManager:
    """Enforces ADR-001 track separation, explicit direction validation, and output routing."""

    def __init__(self, *, allow_arsl_research: bool = False) -> None:
        self.allow_arsl_research = allow_arsl_research

    def classify_track(self, language_pair: LanguagePair) -> TrackRoutePolicy:
        """Return governance tier and routing policy for a validated LanguagePair."""
        if (
            language_pair.sign_language == SignLanguage.ESL
            and language_pair.spoken_language == SpokenLanguage.AR_EG
            and not language_pair.is_research_only
        ):
            return TrackRoutePolicy(
                track_id="esl_areg_primary",
                sign_language=SignLanguage.ESL,
                spoken_language=SpokenLanguage.AR_EG,
                direction=TranslationDirection.SIGN_TO_SPEECH,
                tier=TrackTier.PRIMARY_PRODUCTION,
                is_research_only=False,
                operational_by_default=True,
                description="Primary production track: Egyptian Sign Language (ESL) <-> Egyptian Arabic (ar-EG).",
            )

        if (
            language_pair.sign_language == SignLanguage.ASL
            and language_pair.spoken_language == SpokenLanguage.EN
            and not language_pair.is_research_only
        ):
            return TrackRoutePolicy(
                track_id="asl_en_secondary",
                sign_language=SignLanguage.ASL,
                spoken_language=SpokenLanguage.EN,
                direction=TranslationDirection.SIGN_TO_SPEECH,
                tier=TrackTier.SECONDARY_PRODUCTION,
                is_research_only=False,
                operational_by_default=True,
                description="Secondary production track: American Sign Language (ASL) <-> English (en).",
            )

        if (
            language_pair.sign_language == SignLanguage.ARSL
            and language_pair.spoken_language == SpokenLanguage.AR_MSA
            and language_pair.is_research_only
        ):
            return TrackRoutePolicy(
                track_id="arsl_msa_research",
                sign_language=SignLanguage.ARSL,
                spoken_language=SpokenLanguage.AR_MSA,
                direction=TranslationDirection.SIGN_TO_SPEECH,
                tier=TrackTier.RESEARCH_ONLY,
                is_research_only=True,
                operational_by_default=False,
                description="Isolated research-only track: Arabic Sign Language (ArSL) <-> Modern Standard Arabic (ar-MSA).",
            )

        raise LanguageBoundaryError(
            "Invalid or unsupported language track combination.",
            details=language_pair.model_dump(mode="json"),
        )

    def validate_route(
        self,
        *,
        sign_language: SignLanguage,
        spoken_language: SpokenLanguage,
        direction: TranslationDirection,
        is_research_only: bool = False,
        target_style: SpokenOutputStyle = SpokenOutputStyle.DEFAULT,
        allow_research_track: bool | None = None,
    ) -> TrackRoutePolicy:
        """Validate track, direction, ArSL isolation, and target Arabic output style."""
        if sign_language == SignLanguage.ARSL and not is_research_only:
            raise LanguageBoundaryError(
                "ArSL cannot be routed without is_research_only=True per ADR-001.",
                details={"sign_language": sign_language.value},
            )

        try:
            pair = LanguagePair(
                sign_language=sign_language,
                spoken_language=spoken_language,
                is_research_only=is_research_only,
            )
        except ValueError as exc:
            raise LanguageBoundaryError(
                str(exc),
                details={
                    "sign_language": sign_language.value,
                    "spoken_language": spoken_language.value,
                    "is_research_only": is_research_only,
                },
            ) from exc

        policy = self.classify_track(pair)
        arsl_allowed = (
            self.allow_arsl_research if allow_research_track is None else allow_research_track
        )
        if policy.tier == TrackTier.RESEARCH_ONLY and not arsl_allowed:
            raise LanguageBoundaryError(
                "ArSL research track is disabled on this route per release policy and ADR-001.",
                details={"track_id": policy.track_id},
            )

        if target_style != SpokenOutputStyle.DEFAULT:
            if direction != TranslationDirection.SIGN_TO_SPEECH:
                raise InvalidTranslationDirectionError(
                    "target_style is only applicable to sign_to_speech output generation.",
                    details={"target_style": target_style.value},
                )
            if sign_language == SignLanguage.ASL and target_style != SpokenOutputStyle.DEFAULT:
                raise LanguageBoundaryError(
                    "ASL sign-to-text outputs English ('en'); Arabic output style cannot override ASL.",
                    details={
                        "sign_language": sign_language.value,
                        "target_style": target_style.value,
                    },
                )

        return TrackRoutePolicy(
            track_id=policy.track_id,
            sign_language=policy.sign_language,
            spoken_language=policy.spoken_language,
            direction=direction,
            tier=policy.tier,
            is_research_only=policy.is_research_only,
            operational_by_default=policy.operational_by_default,
            description=policy.description,
        )

    def resolve_effective_target_language(
        self,
        *,
        sign_language: SignLanguage,
        base_spoken_language: SpokenLanguage,
        target_style: SpokenOutputStyle = SpokenOutputStyle.DEFAULT,
    ) -> SpokenLanguage:
        """Resolve requested spoken output style without altering the source sign-language track."""
        if sign_language == SignLanguage.ESL:
            if target_style == SpokenOutputStyle.MODERN_STANDARD_ARABIC:
                return SpokenLanguage.AR_MSA
            return SpokenLanguage.AR_EG
        return base_spoken_language

    def detect_spoken_language(self, text: str) -> LanguageDetectionResult:
        """Conservatively detect script/dialect cues without overriding explicit caller tracks."""
        cleaned = text.strip()
        if not cleaned:
            return LanguageDetectionResult(
                detected_language=None,
                detection_method="empty_input_no_heuristic",
                confidence=0.0,
                is_guaranteed=False,
                uncertainty_reasons=["empty_text"],
            )

        ar_count = len(_ARABIC_CHAR_RE.findall(cleaned))
        en_count = len(_LATIN_LETTER_RE.findall(cleaned))
        total = ar_count + en_count
        if total == 0:
            return LanguageDetectionResult(
                detected_language=None,
                detection_method="numeric_or_punctuation_only",
                confidence=0.0,
                is_guaranteed=False,
                uncertainty_reasons=["no_alphabetic_script_present"],
            )

        mixed = ar_count > 0 and en_count > 0
        reasons: list[str] = []
        if mixed:
            reasons.append("mixed_arabic_and_latin_script")

        if ar_count >= en_count:
            if _EGYPTIAN_DIALECT_HINT_RE.search(cleaned):
                return LanguageDetectionResult(
                    detected_language=SpokenLanguage.AR_EG,
                    detection_method="script_plus_egyptian_lexical_marker_heuristic",
                    confidence=0.72 if not mixed else 0.58,
                    is_guaranteed=False,
                    is_mixed_script=mixed,
                    uncertainty_reasons=reasons + ["heuristic_only_not_authoritative"],
                )
            return LanguageDetectionResult(
                detected_language=SpokenLanguage.AR_EG,
                detection_method="arabic_script_heuristic_cannot_distinguish_eg_vs_msa_reliably",
                confidence=0.50 if not mixed else 0.42,
                is_guaranteed=False,
                is_mixed_script=mixed,
                uncertainty_reasons=reasons + ["arabic_script_shared_between_ar_EG_and_ar_MSA"],
            )

        return LanguageDetectionResult(
            detected_language=SpokenLanguage.EN,
            detection_method="latin_script_heuristic",
            confidence=0.80 if not mixed else 0.55,
            is_guaranteed=False,
            is_mixed_script=mixed,
            uncertainty_reasons=reasons + ["heuristic_only_not_authoritative"],
        )
