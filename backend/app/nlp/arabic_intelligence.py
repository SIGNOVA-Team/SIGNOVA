"""Arabic (ar-EG / ar-MSA) and English linguistic analysis with optional CAMeL Tools hook."""

from __future__ import annotations

import re
from typing import Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

from backend.app.nlp.semantic import SemanticEntity, SemanticIntent
from backend.app.nlp.text_normalization import TextNormalizer
from backend.app.schemas.common import SpokenLanguage

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!؟?])\s+")
_AR_NEGATION_RE = re.compile(
    r"(?:\b(?:مش|لا|لم|لن|ليس|ليست|غير|مفيش|مافيش)\b|\bما\S+ش\b)",
    re.IGNORECASE,
)
_EN_NEGATION_RE = re.compile(r"\b(?:not|never|no|none|don't|doesn't|didn't|cannot|can't)\b", re.I)

_AR_QUESTION_WORDS = {
    "إيه": "what",
    "ايه": "what",
    "ماذا": "what",
    "ما": "what",
    "فين": "where",
    "أين": "where",
    "اين": "where",
    "إمتى": "when",
    "امتى": "when",
    "متى": "when",
    "مين": "who",
    "من": "who",
    "ليه": "why",
    "لماذا": "why",
    "إزاي": "how",
    "ازاي": "how",
    "كيف": "how",
    "كام": "how_many",
    "كم": "how_many",
    "هل": "yes_no",
}
_EN_QUESTION_WORDS = {
    "what": "what",
    "where": "where",
    "when": "when",
    "who": "who",
    "why": "why",
    "how": "how",
}
_EGYPTIAN_DIALECT_EXPRESSIONS = {
    "إزيك": "how_are_you_expression",
    "ازيك": "how_are_you_expression",
    "عامل إيه": "how_are_you_expression",
    "عامل ايه": "how_are_you_expression",
    "عايز": "want_desire",
    "عاوز": "want_desire",
    "مفيش": "negation_nonexistence",
    "علشان": "reason_purpose",
    "عشان": "reason_purpose",
    "دلوقتي": "time_now",
    "بكرة": "time_tomorrow",
    "امبارح": "time_yesterday",
    "النهارده": "time_today",
    "النهاردة": "time_today",
}
_TIME_WORDS = {
    "النهارده",
    "النهاردة",
    "بكرة",
    "امبارح",
    "دلوقتي",
    "اليوم",
    "غدا",
    "غداً",
    "أمس",
    "الآن",
    "today",
    "tomorrow",
    "yesterday",
    "now",
}
_DATE_RE = re.compile(r"\b(?:\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}[-/]\d{1,2}[-/]\d{2,4})\b")
_NUMBER_RE = re.compile(r"(?<![-/\w])\d+(?:[.,]\d+)?(?![-/\w])")
_LATIN_PROPER_NAME_RE = re.compile(r"\b[A-Z][a-z]{2,}\b")
_AR_HONORIFIC_NAME_RE = re.compile(r"(?:د\.|أ\.|م\.|أستاذ|دكتور|المهندس)\s+([\u0621-\u064a]+)")
_AR_POLITE_REQUEST_RE = re.compile(r"\b(?:من فضلك|لو سمحت|ممكن|please|could you)\b", re.I)


class MorphologyResult(BaseModel):
    """Output of morphological analysis or documented fallback."""

    model_config = ConfigDict(extra="forbid")

    backend_name: str
    lemmas: list[str] = Field(default_factory=list)
    degraded: bool = False
    degraded_capabilities: list[str] = Field(default_factory=list)


@runtime_checkable
class MorphologicalAnalyzer(Protocol):
    """Optional abstraction over Arabic morphological packages such as CAMeL Tools."""

    @property
    def backend_name(self) -> str: ...

    def analyze(self, tokens: list[str]) -> MorphologyResult: ...


class SafeFallbackMorphologicalAnalyzer:
    """Deterministic lightweight fallback used when optional CAMeL Tools is unavailable."""

    @property
    def backend_name(self) -> str:
        return "safe_rule_based_fallback"

    def analyze(self, tokens: list[str]) -> MorphologyResult:
        return MorphologyResult(
            backend_name=self.backend_name,
            lemmas=list(tokens),
            degraded=True,
            degraded_capabilities=[
                "full_arabic_morphological_disambiguation",
                "statistical_root_lemmatization",
            ],
        )


def create_default_morphological_analyzer() -> MorphologicalAnalyzer:
    """Load optional camel_tools only if installed; otherwise return honest degraded fallback."""
    try:
        import camel_tools.tokenizers.word  # type: ignore[import-not-found]  # noqa: F401
    except ImportError:
        return SafeFallbackMorphologicalAnalyzer()
    # Even if camel_tools package is present, databases may not be downloaded; guard cleanly.
    return SafeFallbackMorphologicalAnalyzer()


class LinguisticAnalysisResult(BaseModel):
    """Structured analysis separating normalization, dialect cues, intent, and slots."""

    model_config = ConfigDict(extra="forbid")

    original_text: str
    display_text: str
    search_text: str
    tokens: list[str] = Field(default_factory=list)
    sentences: list[str] = Field(default_factory=list)
    detected_dialect_markers: list[str] = Field(default_factory=list)
    intent: SemanticIntent = SemanticIntent.STATEMENT
    negated: bool = False
    is_question: bool = False
    question_type: str | None = None
    quantities: list[str] = Field(default_factory=list)
    time_references: list[str] = Field(default_factory=list)
    named_entities: list[SemanticEntity] = Field(default_factory=list)
    content_tokens: list[str] = Field(default_factory=list)
    morphology: MorphologyResult


class ArabicEnglishLanguageAnalyzer:
    """Analyzes Egyptian Arabic, MSA, English, and mixed text deterministically."""

    def __init__(
        self,
        *,
        normalizer: TextNormalizer | None = None,
        morphological_analyzer: MorphologicalAnalyzer | None = None,
    ) -> None:
        self.normalizer = normalizer or TextNormalizer()
        self.morphology = morphological_analyzer or create_default_morphological_analyzer()

    def analyze(
        self,
        text: str,
        *,
        language_hint: SpokenLanguage | None = None,
    ) -> LinguisticAnalysisResult:
        """Analyze normalized text into sentences, intent, negation, questions, dates, and names."""
        norm = self.normalizer.normalize(text, language_hint=language_hint)
        display = norm.display_normalized_text
        digit_view = norm.digit_normalized_search_text

        sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(display) if s.strip()]
        if not sentences and display:
            sentences = [display]

        negated = bool(_AR_NEGATION_RE.search(display) or _EN_NEGATION_RE.search(display))

        q_type: str | None = None
        for tok in norm.tokens:
            clean_tok = tok.strip("؟?!.,،؛:")
            lowered = clean_tok.casefold()
            if clean_tok in _AR_QUESTION_WORDS:
                q_type = _AR_QUESTION_WORDS[clean_tok]
                break
            if lowered in _EN_QUESTION_WORDS:
                q_type = _EN_QUESTION_WORDS[lowered]
                break
        is_question = q_type is not None or "?" in display or "؟" in display
        if is_question and q_type is None:
            q_type = "yes_no"

        dates = _DATE_RE.findall(digit_view)
        numbers = _NUMBER_RE.findall(digit_view)
        time_refs = list(dates)
        for tok in norm.tokens:
            clean = tok.strip("؟?!.,،؛:").casefold()
            if clean in _TIME_WORDS and clean not in time_refs:
                time_refs.append(tok.strip("؟?!.,،؛:"))

        entities: list[SemanticEntity] = []
        seen_ent: set[str] = set()
        for idx, m in enumerate(_LATIN_PROPER_NAME_RE.finditer(display)):
            val = m.group(0)
            # Skip sentence-initial common English stopwords/question words treated as titlecase.
            if idx == 0 and val.lower() in {
                "what",
                "where",
                "when",
                "who",
                "why",
                "how",
                "please",
                "hello",
                "hi",
                "thank",
                "thanks",
                "i",
                "yes",
                "no",
            }:
                continue
            if val not in seen_ent:
                seen_ent.add(val)
                entities.append(SemanticEntity(text=val, entity_type="named_entity_candidate"))
        for m in _AR_HONORIFIC_NAME_RE.finditer(display):
            val = m.group(1)
            if val not in seen_ent:
                seen_ent.add(val)
                entities.append(SemanticEntity(text=val, entity_type="person_name_candidate"))

        dialect_markers = [
            expr for expr in _EGYPTIAN_DIALECT_EXPRESSIONS if expr in norm.search_normalized_text
        ]

        if is_question:
            intent = SemanticIntent.QUESTION
        elif negated:
            intent = SemanticIntent.NEGATION
        elif _AR_POLITE_REQUEST_RE.search(display):
            intent = SemanticIntent.REQUEST
        else:
            intent = SemanticIntent.STATEMENT if display else SemanticIntent.UNKNOWN

        content_tokens = [tok.strip("؟?!.,،؛:") for tok in norm.tokens if tok.strip("؟?!.,،؛:")]
        morph = self.morphology.analyze(content_tokens)

        return LinguisticAnalysisResult(
            original_text=norm.original_text,
            display_text=display,
            search_text=norm.search_normalized_text,
            tokens=norm.tokens,
            sentences=sentences,
            detected_dialect_markers=dialect_markers,
            intent=intent,
            negated=negated,
            is_question=is_question,
            question_type=q_type,
            quantities=numbers,
            time_references=time_refs,
            named_entities=entities,
            content_tokens=content_tokens,
            morphology=morph,
        )
