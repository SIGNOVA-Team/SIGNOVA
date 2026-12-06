"""Language-aware gloss normalization preserving ordering, provenance, and timing.

Arabic normalization intentionally preserves semantically distinct letters:
- Alef variants (أ / إ / آ / ا) are NOT collapsed.
- Alef Maqsura vs. Ya (ى / ي) are NOT collapsed.
- Ta Marbuta vs. Ha (ة / ه) are NOT collapsed.
Only NFKC Unicode normalization, unsafe zero-width/bidi/control stripping,
whitespace collapsing, and Arabic tashkeel/tatweel removal are applied.
"""

from __future__ import annotations

import re
import unicodedata

from pydantic import BaseModel, ConfigDict, Field

from backend.app.errors import LanguageBoundaryError
from backend.app.schemas.common import SignLanguage
from backend.app.schemas.cv import CVPredictionEvent, GlossCandidate, GlossPrediction

_BIDI_AND_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2066-\u2069\ufeff]")
_ARABIC_DIACRITICS_AND_TATWEEL_RE = re.compile(r"[\u0640\u064b-\u065f\u0670]")
_ARABIC_CHAR_RE = re.compile(r"[\u0600-\u06ff]")
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f]")
_PUNCT_ONLY_RE = re.compile(r"^[^\w\u0600-\u06ff]+$")


class NormalizedGlossToken(BaseModel):
    """Single normalized gloss token retaining original surface form and timing."""

    model_config = ConfigDict(extra="forbid")

    index: int = Field(ge=0)
    original_gloss: str
    normalized_gloss: str
    lookup_key: str
    sign_language: SignLanguage
    confidence: float = Field(ge=0.0, le=1.0)
    start_ms: int | None = Field(default=None, ge=0)
    end_ms: int | None = Field(default=None, ge=0)
    top_k: list[GlossCandidate] = Field(default_factory=list)


class GlossNormalizationResult(BaseModel):
    """Result of normalizing a gloss sequence for a specific sign language."""

    model_config = ConfigDict(extra="forbid")

    sign_language: SignLanguage
    is_research_only: bool = False
    tokens: list[NormalizedGlossToken] = Field(default_factory=list)
    malformed_tokens: list[str] = Field(default_factory=list)
    is_empty: bool = True


def _strip_invisible_and_control(text: str) -> str:
    cleaned = unicodedata.normalize("NFKC", text)
    cleaned = _BIDI_AND_ZERO_WIDTH_RE.sub("", cleaned)
    cleaned = _CONTROL_CHAR_RE.sub(" ", cleaned)
    return " ".join(cleaned.split())


def normalize_gloss_text(
    raw_gloss: str,
    *,
    sign_language: SignLanguage,
) -> tuple[str, str]:
    """Return (normalized_gloss, lookup_key) without inventing or collapsing distinctions."""
    cleaned = _strip_invisible_and_control(raw_gloss)
    if not cleaned or _PUNCT_ONLY_RE.fullmatch(cleaned):
        return "", ""

    if sign_language == SignLanguage.ASL:
        if _ARABIC_CHAR_RE.search(cleaned):
            raise LanguageBoundaryError(
                "ASL gloss identifiers cannot contain Arabic script characters.",
                details={"sign_language": sign_language.value},
            )
        upper = cleaned.upper()
        return upper, upper.casefold()

    if _ARABIC_CHAR_RE.search(cleaned):
        # Preserve أ/إ/آ/ا, ى/ي, and ة/ه; strip only tashkeel diacritics and tatweel.
        arabic_norm = _ARABIC_DIACRITICS_AND_TATWEEL_RE.sub("", cleaned)
        arabic_norm = " ".join(arabic_norm.split())
        if not arabic_norm or _PUNCT_ONLY_RE.fullmatch(arabic_norm):
            return "", ""
        return arabic_norm, arabic_norm.casefold()

    return cleaned, cleaned.casefold()


class GlossNormalizer:
    """Language-aware gloss sequence normalizer respecting ADR-001 boundaries."""

    def normalize_sequence(
        self,
        gloss_predictions: list[GlossPrediction],
        *,
        sign_language: SignLanguage,
        is_research_only: bool = False,
        expected_sign_language: SignLanguage | None = None,
    ) -> GlossNormalizationResult:
        """Normalize ordered gloss predictions while preserving timing and order."""
        if sign_language == SignLanguage.ARSL and not is_research_only:
            raise LanguageBoundaryError(
                "ArSL glosses must remain explicitly tagged is_research_only=True.",
                details={"sign_language": sign_language.value},
            )
        if expected_sign_language is not None and sign_language != expected_sign_language:
            raise LanguageBoundaryError(
                (
                    f"Cannot normalize '{sign_language.value}' glosses as "
                    f"'{expected_sign_language.value}'."
                ),
                details={
                    "expected_sign_language": expected_sign_language.value,
                    "received_sign_language": sign_language.value,
                },
            )

        normalized_tokens: list[NormalizedGlossToken] = []
        malformed_tokens: list[str] = []

        for item in gloss_predictions:
            norm_gloss, lookup_key = normalize_gloss_text(
                item.gloss,
                sign_language=sign_language,
            )
            if not norm_gloss:
                malformed_tokens.append(item.gloss)
                continue

            normalized_tokens.append(
                NormalizedGlossToken(
                    index=len(normalized_tokens),
                    original_gloss=item.gloss,
                    normalized_gloss=norm_gloss,
                    lookup_key=lookup_key,
                    sign_language=sign_language,
                    confidence=item.confidence,
                    start_ms=item.start_ms,
                    end_ms=item.end_ms,
                    top_k=list(item.top_k),
                )
            )

        return GlossNormalizationResult(
            sign_language=sign_language,
            is_research_only=is_research_only,
            tokens=normalized_tokens,
            malformed_tokens=malformed_tokens,
            is_empty=len(normalized_tokens) == 0,
        )

    def normalize_event(
        self,
        event: CVPredictionEvent,
        *,
        expected_sign_language: SignLanguage | None = None,
    ) -> GlossNormalizationResult:
        """Normalize glosses carried by a validated CVPredictionEvent."""
        return self.normalize_sequence(
            event.glosses,
            sign_language=event.sign_language,
            is_research_only=event.is_research_only,
            expected_sign_language=expected_sign_language,
        )
