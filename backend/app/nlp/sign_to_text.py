"""Comprehensive Sign-to-Text NLP v1 engine integrating GlossProcessor, Semantics, and TTS."""

from __future__ import annotations

from datetime import UTC, datetime

from pydantic import BaseModel, ConfigDict, Field

from backend.app.cv_boundary.validator import CVBoundaryService
from backend.app.errors import LanguageBoundaryError
from backend.app.nlp.arabic_intelligence import _SENTENCE_SPLIT_RE
from backend.app.nlp.avatar_tts import TTSHandoffPayload
from backend.app.nlp.context import ContextResolutionResult, SessionContextManager
from backend.app.nlp.cv_adapter import CanonicalCVPredictionInput
from backend.app.nlp.evidence import EvidenceRegistry
from backend.app.nlp.gloss_processing import (
    GlossProcessor,
    NonManualSignalMetadata,
    ProcessedGlossSequence,
)
from backend.app.nlp.provider import (
    NLPGenerationStatus,
    NLPProvider,
    NLPProviderRequest,
    NLPProviderResult,
)
from backend.app.nlp.semantic import (
    InterpretationStatus,
    SemanticRepresentation,
    build_semantic_from_verified_entries,
)
from backend.app.nlp.tracks import SpokenOutputStyle, TrackManager
from backend.app.nlp.validator import (
    NLPResultStatus,
    SemanticGroundingVerifier,
    SeparatedConfidenceReport,
    TranslationOutputValidator,
    TTSHandoffValidator,
    UnconfiguredGroundingVerifier,
)
from backend.app.schemas.common import (
    LanguagePair,
    SignLanguage,
    SpokenLanguage,
    TranslationDirection,
)
from backend.app.schemas.cv import PredictionStatus
from backend.app.schemas.session import ContextTurn
from backend.app.sessions.store import SessionStore


class SignToTextNLPRequest(BaseModel):
    """Canonical Sign-to-Text NLP v1 request accepting structured CV prediction inputs."""

    model_config = ConfigDict(extra="forbid")

    request_id: str = Field(min_length=1)
    session_id: str | None = None
    cv_input: CanonicalCVPredictionInput
    target_spoken_language: SpokenLanguage | None = None
    target_style: SpokenOutputStyle = SpokenOutputStyle.DEFAULT
    use_context: bool = False
    is_research_only: bool = False
    non_manual_signals: NonManualSignalMetadata | None = None


class SignToTextNLPResponse(BaseModel):
    """Comprehensive Sign-to-Text NLP response with Semantic IR, Confidence Breakdown & TTS IR."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = "1.0.0"
    request_id: str
    session_id: str | None = None
    sign_language: SignLanguage
    target_spoken_language: SpokenLanguage
    status: NLPResultStatus
    confirmed: bool = False
    translated_text: str | None = None
    processed_glosses: ProcessedGlossSequence | None = None
    semantic_representation: SemanticRepresentation | None = None
    tts_handoff: TTSHandoffPayload | None = None
    confidence_report: SeparatedConfidenceReport
    evidence_references: list[str] = Field(default_factory=list)
    unsupported_concepts: list[str] = Field(default_factory=list)
    uncertainty_reasons: list[str] = Field(default_factory=list)
    detail: str


def _deterministic_grounded_synthesis(
    *,
    resolved_meanings: list[str],
    target_language: SpokenLanguage,
    negated: bool,
    is_question: bool,
) -> str:
    """Assemble grounded meaning text strictly from already-verified registry entries (no guesses)."""
    base = " ".join(part.strip() for part in resolved_meanings if part.strip())
    if not base:
        return ""
    if negated and target_language in (SpokenLanguage.AR_EG, SpokenLanguage.AR_MSA):
        neg_prefix = "مش " if target_language == SpokenLanguage.AR_EG else "لا "
        if not base.startswith(neg_prefix.strip()):
            base = f"{neg_prefix}{base}"
    elif negated and target_language == SpokenLanguage.EN:
        if not base.lower().startswith("not "):
            base = f"not {base}"
    if is_question:
        q_mark = "؟" if target_language in (SpokenLanguage.AR_EG, SpokenLanguage.AR_MSA) else "?"
        if not base.endswith(("?", "؟")):
            base = f"{base}{q_mark}"
    return base


class SignToTextNLPEngine:
    """Comprehensive Sign-to-Text NLP v1 orchestration honoring all existing hardening rules."""

    def __init__(
        self,
        *,
        cv_boundary: CVBoundaryService,
        evidence_registry: EvidenceRegistry,
        nlp_provider: NLPProvider,
        session_store: SessionStore | None = None,
        grounding_verifier: SemanticGroundingVerifier | None = None,
        output_validator: TranslationOutputValidator | None = None,
        track_manager: TrackManager | None = None,
        gloss_processor: GlossProcessor | None = None,
        allow_test_fixtures: bool = False,
        allow_arsl_research: bool = False,
    ) -> None:
        self.cv_boundary = cv_boundary
        self.evidence_registry = evidence_registry
        self.nlp_provider = nlp_provider
        self.session_store = session_store
        self.context_manager = SessionContextManager(session_store) if session_store else None
        self.grounding_verifier = grounding_verifier or UnconfiguredGroundingVerifier()
        self.output_validator = output_validator or TranslationOutputValidator()
        self.tts_validator = TTSHandoffValidator()
        self.track_manager = track_manager or TrackManager(allow_arsl_research=allow_arsl_research)
        self.gloss_processor = gloss_processor or GlossProcessor(
            confidence_threshold=cv_boundary.acceptance_threshold
        )
        self.allow_test_fixtures = allow_test_fixtures
        self.allow_arsl_research = allow_arsl_research

    async def translate(self, request: SignToTextNLPRequest) -> SignToTextNLPResponse:
        """Execute full 12-stage Sign-to-Text pipeline with strict abstention & grounding."""
        cv_event = request.cv_input.to_cv_prediction_event()
        default_spoken = (
            SpokenLanguage.AR_EG
            if cv_event.sign_language == SignLanguage.ESL
            else (
                SpokenLanguage.EN
                if cv_event.sign_language == SignLanguage.ASL
                else SpokenLanguage.AR_MSA
            )
        )
        requested_base_spoken = request.target_spoken_language or default_spoken
        if (
            cv_event.sign_language == SignLanguage.ESL
            and requested_base_spoken == SpokenLanguage.AR_MSA
        ):
            base_pair_spoken = SpokenLanguage.AR_EG
            effective_style = SpokenOutputStyle.MODERN_STANDARD_ARABIC
        else:
            base_pair_spoken = requested_base_spoken
            effective_style = request.target_style

        route = self.track_manager.validate_route(
            sign_language=cv_event.sign_language,
            spoken_language=base_pair_spoken,
            direction=TranslationDirection.SIGN_TO_SPEECH,
            is_research_only=(cv_event.is_research_only or request.is_research_only),
            target_style=effective_style,
            allow_research_track=self.allow_arsl_research,
        )
        effective_target_spoken = self.track_manager.resolve_effective_target_language(
            sign_language=route.sign_language,
            base_spoken_language=route.spoken_language,
            target_style=effective_style,
        )

        # Production ESL route guard against ArSL cross-mixing.
        if route.is_research_only and not self.allow_arsl_research:
            raise LanguageBoundaryError(
                "ArSL translation is restricted to research-enabled contexts per ADR-001.",
                details={"sign_language": route.sign_language.value},
            )

        cv_eval = self.cv_boundary.evaluate(
            cv_event,
            expected_sign_language=route.sign_language,
        )
        if cv_eval.effective_status == PredictionStatus.REJECTED:
            return self._abstain(
                request=request,
                target_spoken=effective_target_spoken,
                status=NLPResultStatus.INVALID_INPUT,
                reasons=cv_eval.reasons or ["cv_rejected"],
                model_confidence=cv_event.confidence,
                calibration=cv_event.calibration_status.value,
                detail="CV prediction was rejected; NLP translation abstained.",
            )

        if not cv_eval.allow_nlp:
            return self._abstain(
                request=request,
                target_spoken=effective_target_spoken,
                status=NLPResultStatus.UNCERTAIN,
                reasons=cv_eval.reasons or ["cv_uncertain_or_uncalibrated"],
                model_confidence=cv_event.confidence,
                calibration=cv_event.calibration_status.value,
                detail="CV prediction is uncertain or uncalibrated; abstaining.",
            )

        nms = request.non_manual_signals or request.cv_input.non_manual_metadata
        processed = self.gloss_processor.process_event(
            cv_event,
            expected_sign_language=route.sign_language,
            evidence_registry=self.evidence_registry,
            target_spoken_language=effective_target_spoken,
            allow_arsl_research=self.allow_arsl_research,
            non_manual_metadata=nms,
        )
        if not processed.normalized_tokens:
            return self._abstain(
                request=request,
                target_spoken=effective_target_spoken,
                status=NLPResultStatus.INVALID_INPUT,
                reasons=["empty_or_malformed_glosses"],
                model_confidence=cv_event.confidence,
                calibration=cv_event.calibration_status.value,
                processed=processed,
                detail="No valid normalized glosses remain after processing.",
            )

        evidence_res = self.evidence_registry.resolve(
            processed.normalized_tokens,
            sign_language=route.sign_language,
            target_spoken_language=effective_target_spoken,
            allow_arsl_research=self.allow_arsl_research,
        )

        # Fallback style lookup check if ESL->ar-MSA requested while evidence only carries ar-EG.
        if (
            not evidence_res.resolved_entries
            and route.sign_language == SignLanguage.ESL
            and effective_target_spoken == SpokenLanguage.AR_MSA
        ):
            fallback_res = self.evidence_registry.resolve(
                processed.normalized_tokens,
                sign_language=SignLanguage.ESL,
                target_spoken_language=SpokenLanguage.AR_EG,
                allow_arsl_research=False,
            )
            if fallback_res.resolved_entries:
                evidence_res = fallback_res

        unresolved = evidence_res.unresolved_glosses + evidence_res.unverified_glosses
        negated = bool(nms and nms.negation_cue)
        q_type = "non_manual_question" if (nms and nms.question_cue) else None

        pair = LanguagePair(
            sign_language=route.sign_language,
            spoken_language=route.spoken_language,
            is_research_only=route.is_research_only,
        )
        ctx_res = ContextResolutionResult(context_enabled=False)
        if self.context_manager is not None:
            ctx_res = await self.context_manager.get_bounded_context(
                session_id=request.session_id,
                language_pair=pair,
                use_context=request.use_context,
                max_turns=self.nlp_provider.config.max_context_turns,
                source_text_or_glosses=" ".join(
                    t.normalized_gloss for t in processed.normalized_tokens
                ),
            )

        sem = build_semantic_from_verified_entries(
            sign_language=route.sign_language,
            spoken_language=effective_target_spoken,
            source_glosses=[t.normalized_gloss for t in processed.normalized_tokens],
            verified_entries=evidence_res.resolved_entries,
            unresolved_or_unverified=unresolved,
            model_confidence=cv_event.confidence,
            calibration_status=cv_event.calibration_status.value,
            non_manual_signals=nms,
            negated=negated,
            question_type=q_type,
            context_refs=[t.request_id for t in ctx_res.turns_used],
        )

        if len(evidence_res.resolved_entries) == 0:
            return self._abstain(
                request=request,
                target_spoken=effective_target_spoken,
                status=NLPResultStatus.UNSUPPORTED,
                reasons=["missing_or_unverified_semantic_evidence"],
                model_confidence=cv_event.confidence,
                calibration=cv_event.calibration_status.value,
                processed=processed,
                semantic=sem,
                unsupported=unresolved,
                detail="No verified semantic evidence found; zero meaning fabricated.",
            )

        # Partial support: preserve missing tokens and return PARTIAL without inventing missing pieces.
        if not evidence_res.has_verified_evidence_for_all:
            partial_meanings = [
                next(
                    (
                        m.meaning_text
                        for m in e.meanings
                        if m.spoken_language == effective_target_spoken
                    ),
                    e.meanings[0].meaning_text,
                )
                for e in evidence_res.resolved_entries
            ]
            partial_text = _deterministic_grounded_synthesis(
                resolved_meanings=partial_meanings,
                target_language=effective_target_spoken,
                negated=negated,
                is_question=bool(q_type),
            )
            return SignToTextNLPResponse(
                request_id=request.request_id,
                session_id=request.session_id,
                sign_language=route.sign_language,
                target_spoken_language=effective_target_spoken,
                status=NLPResultStatus.PARTIAL,
                confirmed=False,
                translated_text=partial_text or None,
                processed_glosses=processed,
                semantic_representation=sem,
                tts_handoff=TTSHandoffPayload(
                    final_text=partial_text or None,
                    locale=effective_target_spoken,
                    translation_status=NLPResultStatus.PARTIAL.value,
                    speakable=False,
                ),
                confidence_report=SeparatedConfidenceReport(
                    model_confidence=cv_event.confidence,
                    lexical_match_confidence=sem.confidence.lexical_match_confidence,
                    evidence_support_ratio=sem.confidence.evidence_support_ratio,
                    semantic_validation_status=InterpretationStatus.PARTIAL.value,
                ),
                evidence_references=sem.evidence_references,
                unsupported_concepts=unresolved,
                uncertainty_reasons=["partial_verified_coverage"],
                detail="Only part of the gloss sequence has verified evidence; partial meaning only.",
            )

        # Attempt configured external/custom NLP provider if ready; validate + independently ground.
        provider_req = NLPProviderRequest(
            request_id=request.request_id,
            session_id=request.session_id or f"ephem_{request.request_id}",
            language_pair=pair,
            normalized_glosses=processed.normalized_tokens,
            semantic_evidence=evidence_res.resolved_entries,
            context_history=ctx_res.turns_used,
            target_register=effective_target_spoken.value,
        )
        provider_health = await self.nlp_provider.health()
        generated_result: NLPProviderResult = await self.nlp_provider.generate(provider_req)

        if generated_result.status == NLPGenerationStatus.NOT_CONFIGURED:
            # Deterministic grounded realization ONLY when independent grounding verifier approves,
            # otherwise preserve honest NOT_CONFIGURED / unconfirmed boundaries.
            candidate_meanings = [
                next(
                    (
                        m.meaning_text
                        for m in e.meanings
                        if m.spoken_language == effective_target_spoken
                    ),
                    e.meanings[0].meaning_text,
                )
                for e in evidence_res.resolved_entries
            ]
            deterministic_text = _deterministic_grounded_synthesis(
                resolved_meanings=candidate_meanings,
                target_language=effective_target_spoken,
                negated=negated,
                is_question=bool(q_type),
            )
            synth_result = NLPProviderResult(
                provider_name="deterministic_grounded_lexicon_realizer",
                status=NLPGenerationStatus.TRANSLATED,
                generated_text=deterministic_text,
                supported_concept_ids=sem.resolved_concept_ids,
            )
            verdict = self.output_validator.validate(
                synth_result,
                semantic_evidence=evidence_res.resolved_entries,
                target_spoken_language=effective_target_spoken,
                context_history=ctx_res.turns_used,
            )
            grounding = await self.grounding_verifier.verify(
                generated_text=deterministic_text,
                semantic_evidence=evidence_res.resolved_entries,
                context_history=ctx_res.turns_used,
                target_spoken_language=effective_target_spoken,
            )
            if not verdict.valid or not grounding.grounded or grounding.unsupported_claims:
                return self._abstain(
                    request=request,
                    target_spoken=effective_target_spoken,
                    status=NLPResultStatus.NOT_CONFIGURED,
                    reasons=[
                        "nlp_provider_not_configured",
                        grounding.reason or "semantic_grounding_not_configured",
                    ],
                    model_confidence=cv_event.confidence,
                    calibration=cv_event.calibration_status.value,
                    processed=processed,
                    semantic=sem,
                    evidence_refs=sem.evidence_references,
                    detail=provider_health.detail,
                )
            final_text = verdict.validated_text or deterministic_text
        elif generated_result.status != NLPGenerationStatus.TRANSLATED:
            return self._abstain(
                request=request,
                target_spoken=effective_target_spoken,
                status=NLPResultStatus.PROVIDER_ERROR,
                reasons=[generated_result.detail or generated_result.status.value],
                model_confidence=cv_event.confidence,
                calibration=cv_event.calibration_status.value,
                processed=processed,
                semantic=sem,
                evidence_refs=sem.evidence_references,
                detail="Optional NLP provider did not produce a valid grounded translation.",
            )
        else:
            verdict = self.output_validator.validate(
                generated_result,
                semantic_evidence=evidence_res.resolved_entries,
                target_spoken_language=effective_target_spoken,
                context_history=ctx_res.turns_used,
            )
            if not verdict.valid or verdict.validated_text is None:
                return self._abstain(
                    request=request,
                    target_spoken=effective_target_spoken,
                    status=NLPResultStatus.PROVIDER_ERROR,
                    reasons=[verdict.rejection_reason or "provider_output_validation_failed"],
                    model_confidence=cv_event.confidence,
                    calibration=cv_event.calibration_status.value,
                    processed=processed,
                    semantic=sem,
                    evidence_refs=sem.evidence_references,
                    unsupported=verdict.unsupported_concept_ids,
                    detail="Provider output failed structural validation and was rejected.",
                )
            grounding = await self.grounding_verifier.verify(
                generated_text=verdict.validated_text,
                semantic_evidence=evidence_res.resolved_entries,
                context_history=ctx_res.turns_used,
                target_spoken_language=effective_target_spoken,
            )
            if not grounding.grounded or grounding.unsupported_claims:
                return self._abstain(
                    request=request,
                    target_spoken=effective_target_spoken,
                    status=NLPResultStatus.UNCERTAIN,
                    reasons=[grounding.reason or "semantic_grounding_rejected"],
                    model_confidence=cv_event.confidence,
                    calibration=cv_event.calibration_status.value,
                    processed=processed,
                    semantic=sem,
                    evidence_refs=sem.evidence_references,
                    unsupported=list(grounding.unsupported_claims),
                    detail="Provider output failed independent semantic grounding.",
                )
            final_text = verdict.validated_text

        # Store session turn ONLY when an explicit session_id was supplied & context exists.
        if self.session_store is not None and request.session_id and request.use_context:
            await self.session_store.append_context_turn(
                request.session_id,
                ContextTurn(
                    request_id=request.request_id,
                    direction=TranslationDirection.SIGN_TO_SPEECH,
                    sign_language=route.sign_language.value,
                    spoken_language=route.spoken_language.value,
                    glosses=[t.normalized_gloss for t in processed.normalized_tokens],
                    text=final_text,
                    confirmed=True,
                    timestamp=datetime.now(UTC),
                ),
            )

        segments = [s.strip() for s in _SENTENCE_SPLIT_RE.split(final_text) if s.strip()] or [
            final_text
        ]
        tts_payload = TTSHandoffPayload(
            final_text=final_text,
            locale=effective_target_spoken,
            voice_style_hint=effective_target_spoken.value,
            sentence_segments=segments,
            pronunciation_metadata=None,
            translation_status=NLPResultStatus.SUCCESS.value,
            speakable=True,
        )
        tts_ok, _ = self.tts_validator.validate(tts_payload)
        if not tts_ok:
            tts_payload.speakable = False

        return SignToTextNLPResponse(
            request_id=request.request_id,
            session_id=request.session_id,
            sign_language=route.sign_language,
            target_spoken_language=effective_target_spoken,
            status=NLPResultStatus.SUCCESS,
            confirmed=True,
            translated_text=final_text,
            processed_glosses=processed,
            semantic_representation=sem,
            tts_handoff=tts_payload,
            confidence_report=SeparatedConfidenceReport(
                model_confidence=cv_event.confidence,
                lexical_match_confidence=sem.confidence.lexical_match_confidence,
                evidence_support_ratio=sem.confidence.evidence_support_ratio,
                semantic_validation_status=InterpretationStatus.VERIFIED.value,
            ),
            evidence_references=sem.evidence_references,
            detail="Translated from verified lexicon evidence and independent semantic grounding.",
        )

    def _abstain(
        self,
        *,
        request: SignToTextNLPRequest,
        target_spoken: SpokenLanguage,
        status: NLPResultStatus,
        reasons: list[str],
        model_confidence: float | None,
        calibration: str,
        detail: str,
        processed: ProcessedGlossSequence | None = None,
        semantic: SemanticRepresentation | None = None,
        evidence_refs: list[str] | None = None,
        unsupported: list[str] | None = None,
    ) -> SignToTextNLPResponse:
        return SignToTextNLPResponse(
            request_id=request.request_id,
            session_id=request.session_id,
            sign_language=request.cv_input.sign_language,
            target_spoken_language=target_spoken,
            status=status,
            confirmed=False,
            translated_text=None,
            processed_glosses=processed,
            semantic_representation=semantic,
            tts_handoff=TTSHandoffPayload(
                final_text=None,
                locale=target_spoken,
                translation_status=status.value,
                speakable=False,
            ),
            confidence_report=SeparatedConfidenceReport(
                model_confidence=model_confidence,
                lexical_match_confidence=(
                    semantic.confidence.lexical_match_confidence if semantic else None
                ),
                evidence_support_ratio=(
                    semantic.confidence.evidence_support_ratio if semantic else 0.0
                ),
                semantic_validation_status=status.value.lower(),
            ),
            evidence_references=list(evidence_refs or []),
            unsupported_concepts=list(unsupported or []),
            uncertainty_reasons=list(reasons),
            detail=detail,
        )
