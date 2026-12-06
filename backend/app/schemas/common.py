"""Shared schema primitives and explicit supported language-pair policy."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, model_validator


class SignLanguage(StrEnum):
    """Supported sign language identifiers with strict ArSL isolation."""

    ESL = "ESL"
    ASL = "ASL"
    ARSL = "ArSL"


class SpokenLanguage(StrEnum):
    """Supported spoken/written language identifiers."""

    AR_EG = "ar-EG"
    EN = "en"
    AR_MSA = "ar-MSA"


class TranslationDirection(StrEnum):
    """Bidirectional translation modes."""

    SIGN_TO_SPEECH = "sign_to_speech"
    SPEECH_TO_SIGN = "speech_to_sign"


# Explicit documented language-pair policy:
# - Primary product pair: ESL <-> ar-EG (Egyptian Arabic)
# - Secondary product pair: ASL <-> en (English)
# - Isolated research-only pair: ArSL <-> ar-MSA (never production ESL)
SUPPORTED_LANGUAGE_PAIRS: frozenset[tuple[SignLanguage, SpokenLanguage, bool]] = frozenset(
    {
        (SignLanguage.ESL, SpokenLanguage.AR_EG, False),
        (SignLanguage.ASL, SpokenLanguage.EN, False),
        (SignLanguage.ARSL, SpokenLanguage.AR_MSA, True),
    }
)


class LanguagePair(BaseModel):
    """Validated sign-to-spoken language pair enforcing explicit pair policy & ADR-001."""

    model_config = ConfigDict(extra="forbid")

    sign_language: SignLanguage = SignLanguage.ESL
    spoken_language: SpokenLanguage = SpokenLanguage.AR_EG
    is_research_only: bool = False

    @model_validator(mode="after")
    def _validate_linguistic_boundaries(self) -> LanguagePair:
        if self.sign_language == SignLanguage.ARSL and not self.is_research_only:
            raise ValueError(
                "ArSL is an isolated research track per ADR-001; set is_research_only=True "
                "and never treat ArSL as Egyptian Sign Language (ESL)."
            )
        key = (self.sign_language, self.spoken_language, self.is_research_only)
        if key not in SUPPORTED_LANGUAGE_PAIRS:
            raise ValueError(
                f"Unsupported language pair ({self.sign_language.value} -> "
                f"{self.spoken_language.value}, is_research_only={self.is_research_only}). "
                "Supported pairs are ESL<->ar-EG (primary), ASL<->en (secondary), "
                "and ArSL<->ar-MSA (is_research_only=True)."
            )
        return self
