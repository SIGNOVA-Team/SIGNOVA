"""Deterministic, non-destructive Arabic and English text normalization engine.

Produces three separate representations:
1. ``original_text``: Unmodified caller input.
2. ``display_normalized_text``: Safe Unicode NFKC normalization, control/bidi removal,
   and spacing cleanup while preserving letter distinctions (أ / إ / آ / ا, ى / ي, ة / ه),
   numbers, dates, names, and mixed Arabic/English fragments.
3. ``search_normalized_text``: Adds tashkeel/tatweel stripping and case-folding for lookup
   without collapsing semantically distinct Arabic characters.
"""

from __future__ import annotations

import re
import unicodedata

from pydantic import BaseModel, ConfigDict, Field

from backend.app.schemas.common import SpokenLanguage

_BIDI_AND_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2066-\u2069\ufeff]")
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
_WHITESPACE_RE = re.compile(r"\s+")
_ARABIC_TASHKEEL_AND_TATWEEL_RE = re.compile(r"[\u0640\u064b-\u065f\u0670]")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([,.;:!?،؛؟])")
_ARABIC_LETTER_RE = re.compile(r"[\u0621-\u064a\u066e-\u06d3]")
_LATIN_LETTER_RE = re.compile(r"[A-Za-z]")
_ARABIC_DIGIT_TRANS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
_PUNCT_MAP = {
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u2013": "-",
    "\u2014": "-",
}
_PUNCT_TRANS = str.maketrans(_PUNCT_MAP)


class NormalizedTextResult(BaseModel):
    """Structured output preserving original, display-normalized, and search representations."""

    model_config = ConfigDict(extra="forbid")

    original_text: str
    display_normalized_text: str
    search_normalized_text: str
    digit_normalized_search_text: str
    language_hint: SpokenLanguage | None = None
    tokens: list[str] = Field(default_factory=list)
    contains_arabic: bool = False
    contains_latin: bool = False
    contains_mixed_scripts: bool = False
    is_empty: bool = False
    changes_applied: list[str] = Field(default_factory=list)


def _strip_surrogates_and_unsafe(raw_text: str, changes: list[str]) -> str:
    cleaned = raw_text
    # Guard against lone UTF-16 surrogates injected via custom Python strings.
    repaired = "".join(
        "\ufffd" if 0xD800 <= ord(ch) <= 0xDFFF else ch for ch in cleaned
    )
    if repaired != cleaned:
        changes.append("invalid_unicode_surrogate_replaced")
        cleaned = repaired

    nfkc = unicodedata.normalize("NFKC", cleaned)
    if nfkc != cleaned:
        changes.append("unicode_nfkc")
        cleaned = nfkc

    no_bidi = _BIDI_AND_ZERO_WIDTH_RE.sub("", cleaned)
    if no_bidi != cleaned:
        changes.append("strip_bidi_and_zero_width")
        cleaned = no_bidi

    no_ctrl = _CONTROL_CHAR_RE.sub(" ", cleaned)
    if no_ctrl != cleaned:
        changes.append("strip_control_chars")
        cleaned = no_ctrl

    punct_norm = cleaned.translate(_PUNCT_TRANS)
    if punct_norm != cleaned:
        changes.append("normalize_typographic_punctuation")
        cleaned = punct_norm

    collapsed = _WHITESPACE_RE.sub(" ", cleaned).strip()
    if collapsed != cleaned:
        changes.append("normalize_whitespace")
        cleaned = collapsed

    punct_spaced = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", cleaned)
    if punct_spaced != cleaned:
        changes.append("tighten_punctuation_spacing")
        cleaned = punct_spaced

    return cleaned


class TextNormalizer:
    """Deterministic, idempotent Arabic (ar-EG/ar-MSA) & English text normalizer."""

    def normalize(
        self,
        text: str,
        *,
        language_hint: SpokenLanguage | None = None,
    ) -> NormalizedTextResult:
        """Produce original, display-normalized, and conservative search-normalized forms."""
        changes: list[str] = []
        display = _strip_surrogates_and_unsafe(text, changes)

        search = _ARABIC_TASHKEEL_AND_TATWEEL_RE.sub("", display)
        if search != display:
            changes.append("strip_arabic_diacritics_and_tatweel")
        search = _WHITESPACE_RE.sub(" ", search).strip()
        search_casefolded = search.casefold()
        if search_casefolded != search:
            changes.append("casefold_latin_tokens")
            search = search_casefolded

        digit_search = search.translate(_ARABIC_DIGIT_TRANS)
        if digit_search != search:
            changes.append("ascii_digit_index_view")

        has_ar = bool(_ARABIC_LETTER_RE.search(display))
        has_en = bool(_LATIN_LETTER_RE.search(display))
        tokens = display.split() if display else []

        return NormalizedTextResult(
            original_text=text,
            display_normalized_text=display,
            search_normalized_text=search,
            digit_normalized_search_text=digit_search,
            language_hint=language_hint,
            tokens=tokens,
            contains_arabic=has_ar,
            contains_latin=has_en,
            contains_mixed_scripts=(has_ar and has_en),
            is_empty=(len(display) == 0),
            changes_applied=changes,
        )
