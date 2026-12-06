"""Sign-to-text translation orchestration service (fail-closed semantic grounding)."""

from __future__ import annotations

import asyncio
import logging
from datetime import UTC, datetime

from backend.app.cv_boundary.validator import CVBoundaryService
from backend.app.errors import InvalidTranslationDirectionError, LanguageBoundaryError
from backend.app.nlp.evidence import EvidenceRegistry
from backend.app.nlp.normalization import GlossNormalizer
from backend.app.nlp.provider import (
    NLPGenerationStatus,
    NLPProvider,
    NLPProviderRequest,
    NLPProviderResult,
)
from backend.app.nlp.validator import (
    GroundingVerdict,
    SemanticGroundingVerifier,
    TranslationOutputValidator,
    UnconfiguredGroundingVerifier,
)
from backend.app.schemas.common import SignLanguage, SpokenLanguage, TranslationDirection
from backend.app.schemas.cv import PredictionStatus
from backend.app.schemas.session import ContextTurn
from backend.app.schemas.translation import (
    TranslationProviderStatus,
    TranslationRequest,
    TranslationResponse,
)
from backend.app.sessions.store import SessionStore

logger = logging.getLogger("signova.backend")

_REGISTER_BY_LANGUAGE: dict[SpokenLanguage, str] = {
    SpokenLanguage.AR_EG: "egyptian_arabic",
    SpokenLanguage.EN: "english",
    SpokenLanguage.AR_MSA: "modern_standard_arabic",
}


class SignToTextTranslationService:
    """Orchestrates CV validation, normalization, semantic evidence, context, NLP, and grounding."""

    def __init__(
        self,
        *,
        cv_boundary: CVBoundaryService,
        session_store: SessionStore,
        evidence_registry: EvidenceRegistry,
        nlp_provider: NLPProvider,
        normalizer: GlossNormalizer | None = None,
        output_validator: TranslationOutputValidator | None = None,
        grounding_verifier: SemanticGroundingVerifier | None = None,
        allow_test_fixtures: bool = False,
        allow_arsl_research: bool = False,
    ) -> None:
        self.cv_boundary = cv_boundary
        self.session_store = session_store
        self.evidence_registry = evidence_registry
        self.nlp_provider = nlp_provider
        self.normalizer = normalizer or GlossNormalizer()
        self.output_validator = output_validator or TranslationOutputValidator()
        self.grounding_verifier: SemanticGroundingVerifier = (
            grounding_verifier
            if grounding_verifier is not None
            else UnconfiguredGroundingVerifier()
        )
        self.allow_test_fixtures = allow_test_fixtures
        self.allow_arsl_research = allow_arsl_research

    async def translate_sign_to_text(self, request: TranslationRequest) -> TranslationResponse:
        """Execute the guarded Sign->Text pipeline; fails closed without grounding."""
        if request.direction != TranslationDirection.SIGN_TO_SPEECH:
            raise InvalidTranslationDirectionError(
                "Sign-to-text endpoint only accepts direction='sign_to_speech'.",
                details={"received_direction": request.direction.value},
            )
        if request.cv_prediction is None:
            raise InvalidTranslationDirectionError("sign_to_speech requests require cv_prediction.")

        # 1. Session & ADR-001 language pair validation (raises 404 if missing/expired).
        session = await self.session_store.get(request.session_id)
        if request.language_pair != session.language_pair:
            raise LanguageBoundaryError(
                "Request language_pair does not match active session language_pair.",
                details={
                    "session_language_pair": session.language_pair.model_dump(mode="json"),
                    "request_language_pair": request.language_pair.model_dump(mode="json"),
                },
            )

        # Phase 8: Explicitly disable ArSL sign-to-text translation on production route.
        if (
            session.language_pair.sign_language == SignLanguage.ARSL
            or session.language_pair.is_research_only
            or request.cv_prediction.sign_language == SignLanguage.ARSL
            or request.cv_prediction.is_research_only
        ):
            raise LanguageBoundaryError(
                "ArSL sign-to-text translation is not enabled on the production translation "
                "route; ArSL remains an isolated research-only track.",
                details={"sign_language": request.cv_prediction.sign_language.value},
            )

        # 2. CV policy validation (rejected and uncertain events never reach NLP).
        cv_eval = self.cv_boundary.evaluate(
            request.cv_prediction,
            expected_sign_language=session.language_pair.sign_language,
        )

        if cv_eval.effective_status == PredictionStatus.REJECTED:
            return TranslationResponse(
                request_id=request.request_id,
                session_id=request.session_id,
                direction=request.direction,
                language_pair=session.language_pair,
                status=TranslationProviderStatus.UNINTERPRETABLE,
                confirmed=False,
                requires_user_confirmation=False,
                translated_text=None,
                normalized_glosses=[],
                missing_tokens=[],
                confidence=request.cv_prediction.confidence,
                model_version=request.cv_prediction.model_version,
                uncertainty_reason=";".join(cv_eval.reasons) or "cv_rejected",
                detail="CV prediction rejected; NLP translation was not invoked.",
            )

        if not cv_eval.allow_nlp:
            return TranslationResponse(
                request_id=request.request_id,
                session_id=request.session_id,
                direction=request.direction,
                language_pair=session.language_pair,
                status=TranslationProviderStatus.NEEDS_CONFIRMATION,
                confirmed=False,
                requires_user_confirmation=True,
                translated_text=None,
                normalized_glosses=cv_eval.normalized_glosses,
                missing_tokens=[],
                confidence=request.cv_prediction.confidence,
                model_version=request.cv_prediction.model_version,
                uncertainty_reason=";".join(cv_eval.reasons) or "cv_uncertain",
                detail="Uncertain CV prediction requires user confirmation before translation.",
            )

        # 3. Gloss normalization.
        norm_result = self.normalizer.normalize_event(
            request.cv_prediction,
            expected_sign_language=session.language_pair.sign_language,
        )
        if norm_result.is_empty:
            return TranslationResponse(
                request_id=request.request_id,
                session_id=request.session_id,
                direction=request.direction,
                language_pair=session.language_pair,
                status=TranslationProviderStatus.UNINTERPRETABLE,
                confirmed=False,
                requires_user_confirmation=False,
                translated_text=None,
                normalized_glosses=[],
                missing_tokens=norm_result.malformed_tokens,
                confidence=request.cv_prediction.confidence,
                model_version=request.cv_prediction.model_version,
                uncertainty_reason="empty_or_malformed_glosses",
                detail="No valid normalized glosses remain for translation.",
            )

        normalized_gloss_list = [tok.normalized_gloss for tok in norm_result.tokens]

        # 4. Language-scoped semantic evidence resolution.
        evidence_res = self.evidence_registry.resolve(
            norm_result.tokens,
            sign_language=session.language_pair.sign_language,
            target_spoken_language=session.language_pair.spoken_language,
            allow_arsl_research=False,
        )
        if not evidence_res.has_verified_evidence_for_all:
            missing = evidence_res.unresolved_glosses + evidence_res.unverified_glosses
            return TranslationResponse(
                request_id=request.request_id,
                session_id=request.session_id,
                direction=request.direction,
                language_pair=session.language_pair,
                status=TranslationProviderStatus.UNAVAILABLE,
                confirmed=False,
                requires_user_confirmation=False,
                translated_text=None,
                normalized_glosses=normalized_gloss_list,
                missing_tokens=missing,
                confidence=request.cv_prediction.confidence,
                model_version=request.cv_prediction.model_version,
                uncertainty_reason="missing_or_unverified_semantic_evidence",
                detail=(
                    "Verified semantic evidence is unavailable for one or more glosses; "
                    "no translation invented."
                ),
            )

        # 5. Session-isolated context retrieval (confirmed turns only).
        max_turns = self.nlp_provider.config.max_context_turns
        confirmed_context = [
            turn
            for turn in session.context_history
            if turn.confirmed
            and turn.sign_language == session.language_pair.sign_language.value
            and turn.spoken_language == session.language_pair.spoken_language.value
        ]
        bounded_context = confirmed_context[-max_turns:] if max_turns > 0 else []

        # 6. NLP provider invocation with timeout and safe error logging.
        provider_req = NLPProviderRequest(
            request_id=request.request_id,
            session_id=request.session_id,
            language_pair=session.language_pair,
            normalized_glosses=norm_result.tokens,
            semantic_evidence=evidence_res.resolved_entries,
            context_history=bounded_context,
            target_register=_REGISTER_BY_LANGUAGE[session.language_pair.spoken_language],
        )

        provider_result = await self._invoke_provider(provider_req)
        if provider_result.status == NLPGenerationStatus.NOT_CONFIGURED:
            return TranslationResponse(
                request_id=request.request_id,
                session_id=request.session_id,
                direction=request.direction,
                language_pair=session.language_pair,
                status=TranslationProviderStatus.NOT_CONFIGURED,
                confirmed=False,
                requires_user_confirmation=False,
                translated_text=None,
                normalized_glosses=normalized_gloss_list,
                missing_tokens=[],
                confidence=request.cv_prediction.confidence,
                model_version=provider_result.model_version,
                uncertainty_reason="nlp_provider_not_configured",
                detail=provider_result.detail or "NLP provider is not configured.",
            )

        if provider_result.status != NLPGenerationStatus.TRANSLATED:
            return TranslationResponse(
                request_id=request.request_id,
                session_id=request.session_id,
                direction=request.direction,
                language_pair=session.language_pair,
                status=TranslationProviderStatus.UNAVAILABLE,
                confirmed=False,
                requires_user_confirmation=False,
                translated_text=None,
                normalized_glosses=normalized_gloss_list,
                missing_tokens=[],
                confidence=request.cv_prediction.confidence,
                model_version=provider_result.model_version,
                uncertainty_reason=provider_result.detail or provider_result.status.value,
                detail="NLP provider did not produce a confirmed translation.",
            )

        # 7. Syntactic/structural output validation.
        verdict = self.output_validator.validate(
            provider_result,
            semantic_evidence=evidence_res.resolved_entries,
            target_spoken_language=session.language_pair.spoken_language,
            context_history=bounded_context,
        )
        if not verdict.valid or verdict.validated_text is None:
            return TranslationResponse(
                request_id=request.request_id,
                session_id=request.session_id,
                direction=request.direction,
                language_pair=session.language_pair,
                status=TranslationProviderStatus.UNAVAILABLE,
                confirmed=False,
                requires_user_confirmation=False,
                translated_text=None,
                normalized_glosses=normalized_gloss_list,
                missing_tokens=[],
                unsupported_concept_ids=verdict.unsupported_concept_ids,
                confidence=request.cv_prediction.confidence,
                model_version=provider_result.model_version,
                uncertainty_reason=verdict.rejection_reason or "output_validation_failed",
                detail="Generated output failed structural output validation.",
            )

        # 8. Mandatory independent semantic grounding verification (always fails closed).
        grounding = await self._invoke_grounding_verifier(
            generated_text=verdict.validated_text,
            semantic_evidence=evidence_res.resolved_entries,
            context_history=bounded_context,
            target_spoken_language=session.language_pair.spoken_language,
        )
        if not grounding.grounded or grounding.unsupported_claims:
            reason = (
                "unsupported_claims_present"
                if (grounding.grounded and grounding.unsupported_claims)
                else (grounding.reason or "semantic_grounding_failed")
            )
            return TranslationResponse(
                request_id=request.request_id,
                session_id=request.session_id,
                direction=request.direction,
                language_pair=session.language_pair,
                status=TranslationProviderStatus.UNAVAILABLE,
                confirmed=False,
                requires_user_confirmation=False,
                translated_text=None,
                normalized_glosses=normalized_gloss_list,
                missing_tokens=[],
                unsupported_concept_ids=list(grounding.unsupported_claims),
                confidence=request.cv_prediction.confidence,
                model_version=provider_result.model_version,
                uncertainty_reason=reason,
                detail="Generated output did not pass independent semantic grounding.",
            )

        # 9. Persist sanitized confirmed turn ONLY after independent grounding passes.
        await self.session_store.append_context_turn(
            request.session_id,
            ContextTurn(
                request_id=request.request_id,
                direction=request.direction,
                sign_language=session.language_pair.sign_language.value,
                spoken_language=session.language_pair.spoken_language.value,
                glosses=normalized_gloss_list,
                text=verdict.validated_text,
                confirmed=True,
                timestamp=datetime.now(UTC),
            ),
        )

        combined_confidence = (
            min(request.cv_prediction.confidence, provider_result.confidence)
            if provider_result.confidence is not None
            else request.cv_prediction.confidence
        )
        return TranslationResponse(
            request_id=request.request_id,
            session_id=request.session_id,
            direction=request.direction,
            language_pair=session.language_pair,
            status=TranslationProviderStatus.TRANSLATED,
            confirmed=True,
            requires_user_confirmation=False,
            translated_text=verdict.validated_text,
            normalized_glosses=normalized_gloss_list,
            missing_tokens=[],
            confidence=combined_confidence,
            model_version=provider_result.model_version,
            uncertainty_reason=None,
            detail="Translated from verified semantic evidence and independent grounding.",
        )

    async def _invoke_provider(self, request: NLPProviderRequest) -> NLPProviderResult:
        timeout = self.nlp_provider.config.timeout_seconds
        provider_id = self.nlp_provider.config.provider_name
        try:
            return await asyncio.wait_for(self.nlp_provider.generate(request), timeout=timeout)
        except TimeoutError:
            logger.warning(
                "NLP provider timed out",
                extra={
                    "provider_id": provider_id,
                    "error_category": "provider_timeout",
                    "timeout_seconds": timeout,
                },
            )
            return NLPProviderResult(
                provider_name=provider_id,
                model_version=self.nlp_provider.config.model_version,
                status=NLPGenerationStatus.UNAVAILABLE,
                detail="provider_timeout",
            )
        except Exception as exc:
            # Never log raw provider exception strings/tracebacks that may echo secrets.
            logger.error(
                "NLP provider invocation failed",
                extra={
                    "provider_id": provider_id,
                    "error_category": "provider_error",
                    "exception_type": type(exc).__name__,
                },
            )
            return NLPProviderResult(
                provider_name=provider_id,
                model_version=self.nlp_provider.config.model_version,
                status=NLPGenerationStatus.UNAVAILABLE,
                detail="provider_error",
            )

    async def _invoke_grounding_verifier(
        self,
        *,
        generated_text: str,
        semantic_evidence: list,
        context_history: list[ContextTurn],
        target_spoken_language: SpokenLanguage,
    ) -> GroundingVerdict:
        if self.grounding_verifier is None:
            return GroundingVerdict(
                grounded=False,
                reason="semantic_grounding_verifier_missing",
            )
        if self.grounding_verifier.is_test_fixture and not self.allow_test_fixtures:
            return GroundingVerdict(
                grounded=False,
                reason="grounding_verifier_test_fixture_forbidden",
            )

        verifier_id = self.grounding_verifier.verifier_id
        timeout = self.grounding_verifier.timeout_seconds
        try:
            return await asyncio.wait_for(
                self.grounding_verifier.verify(
                    generated_text=generated_text,
                    semantic_evidence=semantic_evidence,
                    context_history=context_history,
                    target_spoken_language=target_spoken_language,
                ),
                timeout=timeout,
            )
        except TimeoutError:
            logger.warning(
                "Semantic grounding verifier timed out",
                extra={
                    "provider_id": verifier_id,
                    "error_category": "grounding_verifier_timeout",
                    "timeout_seconds": timeout,
                },
            )
            return GroundingVerdict(grounded=False, reason="grounding_verifier_timeout")
        except Exception as exc:
            logger.error(
                "Semantic grounding verifier failed",
                extra={
                    "provider_id": verifier_id,
                    "error_category": "grounding_verifier_error",
                    "exception_type": type(exc).__name__,
                },
            )
            return GroundingVerdict(grounded=False, reason="grounding_verifier_error")
