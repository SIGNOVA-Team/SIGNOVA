"""Text-to-Sign translation engine with track-independent grammar and Avatar IR validation."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

from backend.app.nlp.arabic_intelligence import (
    ArabicEnglishLanguageAnalyzer,
    LinguisticAnalysisResult,
)
from backend.app.nlp.avatar_tts import (
    AvatarPayload,
    AvatarSignUnit,
    AvatarValidationStatus,
    NonManualInstruction,
)
from backend.app.nlp.context import ContextResolutionResult, SessionContextManager
from backend.app.nlp.evidence import EvidenceRegistry, GlossEvidenceEntry
from backend.app.nlp.semantic import (
    ConfidenceBreakdown,
    InterpretationStatus,
    SemanticConceptRef,
    SemanticIntent,
    SemanticRepresentation,
)
from backend.app.nlp.text_normalization import TextNormalizer
from backend.app.nlp.tracks import LanguageDetectionResult, TrackManager
from backend.app.nlp.validator import NLPResultStatus, SeparatedConfidenceReport
from backend.app.schemas.common import (
    LanguagePair,
    SignLanguage,
    SpokenLanguage,
    TranslationDirection,
)
from backend.app.sessions.store import SessionStore


class GrammarOrderingRule(StrEnum):
    """Language-track sign grammar ordering rules (independent of spoken word order)."""

    ESL_TOPIC_COMMENT_WH_NEG_FINAL = "esl_topic_comment_wh_neg_final"
    ASL_TOPIC_COMMENT_WH_FINAL = "asl_topic_comment_wh_final"
    ARSL_RESEARCH_ORDERING = "arsl_research_ordering"


class TextToSignRequest(BaseModel):
    """Typed request payload for Text-to-Sign translation."""

    model_config = ConfigDict(extra="forbid")

    request_id: str = Field(min_length=1)
    session_id: str | None = None
    source_text: str = Field(min_length=1, max_length=2000)
    sign_language: SignLanguage = SignLanguage.ESL
    spoken_language: SpokenLanguage = SpokenLanguage.AR_EG
    is_research_only: bool = False
    use_context: bool = False
    auto_detect_language: bool = False


class TextToSignResponse(BaseModel):
    """Typed response payload returning sign grammar order, semantic IR, and Avatar IR."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = "1.0.0"
    request_id: str
    session_id: str | None = None
    sign_language: SignLanguage
    spoken_language: SpokenLanguage
    status: NLPResultStatus
    language_detection: LanguageDetectionResult | None = None
    analysis: LinguisticAnalysisResult
    semantic_representation: SemanticRepresentation
    avatar_payload: AvatarPayload
    confidence_report: SeparatedConfidenceReport
    unsupported_tokens: list[str] = Field(default_factory=list)
    missing_sign_assets: list[str] = Field(default_factory=list)
    uncertainty_reasons: list[str] = Field(default_factory=list)
    detail: str


_STOPWORDS_LIGHT = {
    "في",
    "من",
    "على",
    "إلى",
    "الى",
    "عن",
    "أن",
    "ان",
    "إن",
    "the",
    "a",
    "an",
    "is",
    "are",
    "am",
    "to",
    "of",
}


class SignGrammarOrderer:
    """Applies track-specific grammatical ordering independent of spoken Arabic/English syntax."""

    def template_for(self, sign_language: SignLanguage) -> GrammarOrderingRule:
        if sign_language == SignLanguage.ESL:
            return GrammarOrderingRule.ESL_TOPIC_COMMENT_WH_NEG_FINAL
        if sign_language == SignLanguage.ASL:
            return GrammarOrderingRule.ASL_TOPIC_COMMENT_WH_FINAL
        return GrammarOrderingRule.ARSL_RESEARCH_ORDERING

    def reorder_entries(
        self,
        entries: list[GlossEvidenceEntry],
        *,
        sign_language: SignLanguage,
        analysis: LinguisticAnalysisResult,
    ) -> list[GlossEvidenceEntry]:
        """Apply Time -> Topic/Entities -> Comment/Action -> Question/Negation sign order."""
        time_entries: list[GlossEvidenceEntry] = []
        question_neg_entries: list[GlossEvidenceEntry] = []
        core_entries: list[GlossEvidenceEntry] = []

        time_set = {t.casefold() for t in analysis.time_references}
        for entry in entries:
            g_low = entry.normalized_gloss.casefold()
            if g_low in time_set or "time" in entry.concept.domain.lower():
                time_entries.append(entry)
            elif any(
                tag in entry.grammatical_properties for tag in ("wh_question", "negation_marker")
            ):
                question_neg_entries.append(entry)
            else:
                core_entries.append(entry)

        ordered = time_entries + core_entries + question_neg_entries
        return ordered


class TextToSignTranslationEngine:
    """Complete reverse Text -> Semantics -> Sign Lexicon -> Sign Grammar -> Avatar IR engine."""

    def __init__(
        self,
        *,
        evidence_registry: EvidenceRegistry,
        session_store: SessionStore | None = None,
        track_manager: TrackManager | None = None,
        normalizer: TextNormalizer | None = None,
        analyzer: ArabicEnglishLanguageAnalyzer | None = None,
        grammar_orderer: SignGrammarOrderer | None = None,
        allow_arsl_research: bool = False,
    ) -> None:
        self.evidence_registry = evidence_registry
        self.session_store = session_store
        self.context_manager = SessionContextManager(session_store) if session_store else None
        self.track_manager = track_manager or TrackManager(allow_arsl_research=allow_arsl_research)
        self.normalizer = normalizer or TextNormalizer()
        self.analyzer = analyzer or ArabicEnglishLanguageAnalyzer(normalizer=self.normalizer)
        self.grammar_orderer = grammar_orderer or SignGrammarOrderer()
        self.allow_arsl_research = allow_arsl_research

    async def translate(self, request: TextToSignRequest) -> TextToSignResponse:
        """Translate Arabic/English text to a validated AvatarPayload without inventing assets."""
        route = self.track_manager.validate_route(
            sign_language=request.sign_language,
            spoken_language=request.spoken_language,
            direction=TranslationDirection.SPEECH_TO_SIGN,
            is_research_only=request.is_research_only,
            allow_research_track=self.allow_arsl_research,
        )
        pair = LanguagePair(
            sign_language=route.sign_language,
            spoken_language=route.spoken_language,
            is_research_only=route.is_research_only,
        )

        detection: LanguageDetectionResult | None = None
        if request.auto_detect_language:
            # Never silently overrides explicit track; returned strictly as informational hint.
            detection = self.track_manager.detect_spoken_language(request.source_text)

        analysis = self.analyzer.analyze(request.source_text, language_hint=request.spoken_language)
        if not analysis.content_tokens:
            empty_sem = SemanticRepresentation(
                sign_language=request.sign_language,
                spoken_language=request.spoken_language,
                direction=TranslationDirection.SPEECH_TO_SIGN,
                source_text=request.source_text,
                intent=SemanticIntent.UNKNOWN,
                uncertainty_reasons=["empty_or_non_lexical_text"],
                interpretation_status=InterpretationStatus.UNSUPPORTED,
            )
            avatar = AvatarPayload(
                sequence_id=f"seq_{request.request_id}",
                sign_language=request.sign_language,
                grammar_template_applied=self.grammar_orderer.template_for(
                    request.sign_language
                ).value,
                playable=False,
                validation_status=AvatarValidationStatus.UNAVAILABLE_NO_VERIFIED_SIGNS,
                limitations=["empty_input"],
            )
            return TextToSignResponse(
                request_id=request.request_id,
                session_id=request.session_id,
                sign_language=request.sign_language,
                spoken_language=request.spoken_language,
                status=NLPResultStatus.INVALID_INPUT,
                language_detection=detection,
                analysis=analysis,
                semantic_representation=empty_sem,
                avatar_payload=avatar,
                confidence_report=SeparatedConfidenceReport(
                    semantic_validation_status="invalid_input"
                ),
                uncertainty_reasons=["empty_or_non_lexical_text"],
                detail="Input contains no lexical content.",
            )

        ctx_res = ContextResolutionResult(context_enabled=False)
        if self.context_manager is not None:
            ctx_res = await self.context_manager.get_bounded_context(
                session_id=request.session_id,
                language_pair=pair,
                use_context=request.use_context,
                source_text_or_glosses=analysis.display_text,
            )

        # Strip purely syntactic stopwords during concept lookup while keeping negatives & WH words.
        lookup_terms = [
            tok for tok in analysis.content_tokens if tok.casefold() not in _STOPWORDS_LIGHT
        ]
        if not lookup_terms:
            lookup_terms = list(analysis.content_tokens)

        matched_entries: list[GlossEvidenceEntry] = []
        unresolved_tokens: list[str] = []
        if hasattr(self.evidence_registry, "lookup_for_text_to_sign"):
            matched_entries, unresolved_tokens = self.evidence_registry.lookup_for_text_to_sign(
                lookup_terms,
                sign_language=request.sign_language,
                source_spoken_language=request.spoken_language,
                allow_arsl_research=self.allow_arsl_research,
            )
        else:
            unresolved_tokens = list(lookup_terms)

        ordered_entries = self.grammar_orderer.reorder_entries(
            matched_entries,
            sign_language=request.sign_language,
            analysis=analysis,
        )

        # Build Avatar units strictly from verified entries that carry verified sign_asset_id.
        sign_units: list[AvatarSignUnit] = []
        missing_assets: list[str] = []
        concept_refs: list[SemanticConceptRef] = []
        evidence_refs: list[str] = []
        resolved_ids: list[str] = []
        cursor_ms = 0

        nms_instruction = (
            NonManualInstruction(
                negation_headshake=analysis.negated,
                question_brow_cue=analysis.is_question,
                eyebrow_cue=("furrowed_or_raised" if analysis.is_question else None),
            )
            if (analysis.negated or analysis.is_question)
            else None
        )

        for idx, entry in enumerate(ordered_entries):
            concept_refs.append(
                SemanticConceptRef(
                    concept_id=entry.concept.concept_id,
                    canonical_name=entry.concept.canonical_name,
                    source_token=entry.normalized_gloss,
                    verified=True,
                    verification_state=entry.verification_state.value,
                    evidence_provenance=entry.provenance,
                    spoken_equivalents={
                        m.spoken_language.value: m.meaning_text for m in entry.meanings
                    },
                )
            )
            resolved_ids.append(entry.concept.concept_id)
            evidence_refs.append(f"{entry.provenance.source_dataset}:{entry.gloss_id}")

            has_asset = bool(entry.sign_asset_id and entry.sign_asset_id.strip())
            if not has_asset:
                missing_assets.append(entry.concept.concept_id)

            unit_duration = 800
            sign_units.append(
                AvatarSignUnit(
                    order_index=idx,
                    concept_id=entry.concept.concept_id,
                    gloss=entry.normalized_gloss,
                    sign_asset_id=entry.sign_asset_id if has_asset else None,
                    is_verified_asset=has_asset,
                    duration_hint_ms=unit_duration,
                    start_ms=cursor_ms,
                    end_ms=cursor_ms + unit_duration,
                    non_manual_instructions=nms_instruction
                    if idx == len(ordered_entries) - 1
                    else None,
                    source_tokens=[entry.normalized_gloss],
                )
            )
            cursor_ms += unit_duration

        reasons: list[str] = []
        if unresolved_tokens:
            reasons.append("unsupported_concepts_in_text")
        if missing_assets:
            reasons.append("missing_verified_sign_assets")
        if ctx_res.insufficient_context and ctx_res.clarification_needed_reason:
            reasons.append(ctx_res.clarification_needed_reason)

        all_concepts_resolved = len(matched_entries) > 0 and len(unresolved_tokens) == 0
        all_assets_verified = len(sign_units) > 0 and len(missing_assets) == 0

        if len(matched_entries) == 0:
            interp_status = InterpretationStatus.UNSUPPORTED
            nlp_status = NLPResultStatus.UNSUPPORTED
            avatar_status = AvatarValidationStatus.UNAVAILABLE_NO_VERIFIED_SIGNS
            playable = False
            detail = (
                "No verified sign-language lexicon concepts matched the input text; "
                "no sign sequence or avatar assets were fabricated."
            )
        elif not all_concepts_resolved or not all_assets_verified:
            interp_status = InterpretationStatus.PARTIAL
            nlp_status = NLPResultStatus.PARTIAL
            avatar_status = AvatarValidationStatus.PARTIAL_MISSING_ASSETS
            playable = False
            detail = (
                "Partial lexical or sign-asset coverage only; missing concepts/assets are preserved "
                "and avatar playback remains blocked (playable=False)."
            )
        else:
            interp_status = InterpretationStatus.VERIFIED
            nlp_status = NLPResultStatus.SUCCESS
            avatar_status = AvatarValidationStatus.PLAYABLE_VERIFIED
            playable = True
            detail = "All concepts resolved to verified sign assets under track-specific grammar."

        support_ratio = (len(matched_entries) / len(lookup_terms)) if lookup_terms else 0.0
        lexical_conf = (
            min(e.evidence_confidence for e in matched_entries) if matched_entries else None
        )

        semantic_rep = SemanticRepresentation(
            sign_language=request.sign_language,
            spoken_language=request.spoken_language,
            direction=TranslationDirection.SPEECH_TO_SIGN,
            source_text=request.source_text,
            intent=analysis.intent,
            concepts=concept_refs,
            entities=analysis.named_entities,
            negated=analysis.negated,
            question_type=analysis.question_type,
            time_references=analysis.time_references,
            quantities=analysis.quantities,
            temporal_order=[u.gloss for u in sign_units],
            context_refs=[t.request_id for t in ctx_res.turns_used],
            resolved_concept_ids=resolved_ids,
            evidence_references=evidence_refs,
            unsupported_concepts=unresolved_tokens,
            uncertainty_reasons=reasons,
            confidence=ConfidenceBreakdown(
                model_confidence=None,
                lexical_match_confidence=lexical_conf,
                evidence_support_ratio=support_ratio,
                semantic_validation_status=interp_status,
                calibration_status="lexicon_lookup_deterministic",
            ),
            interpretation_status=interp_status,
        )

        avatar_payload = AvatarPayload(
            sequence_id=f"seq_{request.request_id}",
            sign_language=request.sign_language,
            grammar_template_applied=self.grammar_orderer.template_for(request.sign_language).value,
            sign_units=sign_units,
            missing_asset_concepts=missing_assets,
            unsupported_concepts=unresolved_tokens,
            sequence_confidence=lexical_conf,
            limitations=reasons,
            playable=playable,
            validation_status=avatar_status,
        )

        return TextToSignResponse(
            request_id=request.request_id,
            session_id=request.session_id,
            sign_language=request.sign_language,
            spoken_language=request.spoken_language,
            status=nlp_status,
            language_detection=detection,
            analysis=analysis,
            semantic_representation=semantic_rep,
            avatar_payload=avatar_payload,
            confidence_report=SeparatedConfidenceReport(
                model_confidence=None,
                lexical_match_confidence=lexical_conf,
                evidence_support_ratio=support_ratio,
                semantic_validation_status=interp_status.value,
            ),
            unsupported_tokens=unresolved_tokens,
            missing_sign_assets=missing_assets,
            uncertainty_reasons=reasons,
            detail=detail,
        )
