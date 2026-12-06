"""Versioned intermediate semantic representation decoupling signs, meaning, and text."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

from backend.app.nlp.evidence import EvidenceProvenance, GlossEvidenceEntry
from backend.app.nlp.gloss_processing import NonManualSignalMetadata
from backend.app.schemas.common import SignLanguage, SpokenLanguage, TranslationDirection


class SemanticIntent(StrEnum):
    """High-level communicative intent recognized in the semantic layer."""

    STATEMENT = "statement"
    QUESTION = "question"
    GREETING = "greeting"
    REQUEST = "request"
    NEGATION = "negation"
    UNKNOWN = "unknown"


class InterpretationStatus(StrEnum):
    """Semantic grounding status separating LLM proposals from verified concepts."""

    VERIFIED = "verified"
    PARTIAL = "partial"
    UNCERTAIN = "uncertain"
    UNSUPPORTED = "unsupported"


class SemanticConceptRef(BaseModel):
    """Single concept reference tied explicitly to provenance or marked unsupported."""

    model_config = ConfigDict(extra="forbid")

    concept_id: str
    canonical_name: str
    source_token: str
    verified: bool = False
    verification_state: str = "unverified"
    evidence_provenance: EvidenceProvenance | None = None
    spoken_equivalents: dict[str, str] = Field(default_factory=dict)


class SemanticEntity(BaseModel):
    """Structured entity extracted from text or verified concept slots."""

    model_config = ConfigDict(extra="forbid")

    text: str
    entity_type: str
    normalized_value: str | None = None


class ConfidenceBreakdown(BaseModel):
    """Separates CV, lexical match, evidence support, validation, and release status."""

    model_config = ConfigDict(extra="forbid")

    model_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    lexical_match_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    evidence_support_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    semantic_validation_status: InterpretationStatus = InterpretationStatus.UNSUPPORTED
    release_status: str = "unapproved_for_production_without_verified_lexicon"
    calibration_status: str = "uncalibrated"


class SemanticRepresentation(BaseModel):
    """Intermediate typed semantic meaning bridging CV glosses / text and final surface form."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = "1.0.0"
    sign_language: SignLanguage
    spoken_language: SpokenLanguage
    direction: TranslationDirection
    source_gloss_sequence: list[str] = Field(default_factory=list)
    source_text: str | None = None
    intent: SemanticIntent = SemanticIntent.UNKNOWN
    concepts: list[SemanticConceptRef] = Field(default_factory=list)
    entities: list[SemanticEntity] = Field(default_factory=list)
    attributes: dict[str, str] = Field(default_factory=dict)
    relationships: list[str] = Field(default_factory=list)
    negated: bool = False
    question_type: str | None = None
    time_references: list[str] = Field(default_factory=list)
    quantities: list[str] = Field(default_factory=list)
    directional_notes: list[str] = Field(default_factory=list)
    non_manual_signals: NonManualSignalMetadata | None = None
    temporal_order: list[str] = Field(default_factory=list)
    context_refs: list[str] = Field(default_factory=list)
    resolved_concept_ids: list[str] = Field(default_factory=list)
    evidence_references: list[str] = Field(default_factory=list)
    unsupported_concepts: list[str] = Field(default_factory=list)
    uncertainty_reasons: list[str] = Field(default_factory=list)
    confidence: ConfidenceBreakdown = Field(default_factory=ConfidenceBreakdown)
    interpretation_status: InterpretationStatus = InterpretationStatus.UNSUPPORTED
    llm_proposed_only: bool = False


def build_semantic_from_verified_entries(
    *,
    sign_language: SignLanguage,
    spoken_language: SpokenLanguage,
    source_glosses: list[str],
    verified_entries: list[GlossEvidenceEntry],
    unresolved_or_unverified: list[str],
    model_confidence: float | None,
    calibration_status: str,
    non_manual_signals: NonManualSignalMetadata | None = None,
    negated: bool = False,
    question_type: str | None = None,
    time_references: list[str] | None = None,
    quantities: list[str] | None = None,
    context_refs: list[str] | None = None,
) -> SemanticRepresentation:
    """Construct a SemanticRepresentation strictly from verified registry entries."""
    concept_refs: list[SemanticConceptRef] = []
    evidence_uris: list[str] = []
    resolved_ids: list[str] = []

    for entry in verified_entries:
        eq_map = {m.spoken_language.value: m.meaning_text for m in entry.meanings}
        concept_refs.append(
            SemanticConceptRef(
                concept_id=entry.concept.concept_id,
                canonical_name=entry.concept.canonical_name,
                source_token=entry.normalized_gloss,
                verified=True,
                verification_state=entry.verification_state.value,
                evidence_provenance=entry.provenance,
                spoken_equivalents=eq_map,
            )
        )
        resolved_ids.append(entry.concept.concept_id)
        evidence_uris.append(f"{entry.provenance.source_dataset}:{entry.gloss_id}")

    total_tokens = len(source_glosses)
    support_ratio = (len(verified_entries) / total_tokens) if total_tokens > 0 else 0.0

    lexical_conf = (
        min(entry.evidence_confidence for entry in verified_entries) if verified_entries else None
    )

    reasons: list[str] = []
    if unresolved_or_unverified:
        reasons.append("missing_or_unverified_concepts")

    if len(verified_entries) == 0:
        status = InterpretationStatus.UNSUPPORTED
    elif unresolved_or_unverified:
        status = InterpretationStatus.PARTIAL
    else:
        status = InterpretationStatus.VERIFIED

    intent = SemanticIntent.STATEMENT
    if question_type or (non_manual_signals and non_manual_signals.question_cue):
        intent = SemanticIntent.QUESTION
    elif negated or (non_manual_signals and non_manual_signals.negation_cue):
        intent = SemanticIntent.NEGATION
    elif any(ref.canonical_name.lower() in {"greeting", "hello", "salaam"} for ref in concept_refs):
        intent = SemanticIntent.GREETING

    return SemanticRepresentation(
        sign_language=sign_language,
        spoken_language=spoken_language,
        direction=TranslationDirection.SIGN_TO_SPEECH,
        source_gloss_sequence=list(source_glosses),
        intent=intent,
        concepts=concept_refs,
        negated=bool(negated or (non_manual_signals and non_manual_signals.negation_cue)),
        question_type=question_type
        or (
            "non_manual_question"
            if (non_manual_signals and non_manual_signals.question_cue)
            else None
        ),
        time_references=list(time_references or []),
        quantities=list(quantities or []),
        non_manual_signals=non_manual_signals,
        temporal_order=list(source_glosses),
        context_refs=list(context_refs or []),
        resolved_concept_ids=resolved_ids,
        evidence_references=evidence_uris,
        unsupported_concepts=list(unresolved_or_unverified),
        uncertainty_reasons=reasons,
        confidence=ConfidenceBreakdown(
            model_confidence=model_confidence,
            lexical_match_confidence=lexical_conf,
            evidence_support_ratio=support_ratio,
            semantic_validation_status=status,
            calibration_status=calibration_status,
        ),
        interpretation_status=status,
        llm_proposed_only=False,
    )
