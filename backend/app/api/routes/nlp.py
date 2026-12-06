"""Versioned /api/v1/nlp routes exposing Sign-to-Text, Text-to-Sign, Normalization, Analysis, & Capabilities."""

from __future__ import annotations

from datetime import UTC, datetime

from fastapi import APIRouter
from pydantic import BaseModel, ConfigDict, Field

from backend.app.dependencies import (
    EvidenceRegistryDep,
    GroundingVerifierDep,
    NLPProviderDep,
    SettingsDep,
    SignToTextNLPEngineDep,
    TextAnalyzerDep,
    TextNormalizerDep,
    TextToSignEngineDep,
)
from backend.app.nlp.arabic_intelligence import LinguisticAnalysisResult
from backend.app.nlp.sign_to_text import SignToTextNLPRequest, SignToTextNLPResponse
from backend.app.nlp.text_normalization import NormalizedTextResult
from backend.app.nlp.text_to_sign import TextToSignRequest, TextToSignResponse
from backend.app.nlp.tracks import LanguageDetectionResult, TrackManager
from backend.app.schemas.common import SignLanguage, SpokenLanguage
from backend.app.schemas.system import ComponentReadiness, ComponentStatus, StandardErrorResponse

router = APIRouter(prefix="/nlp", tags=["nlp"])


class NormalizeRequest(BaseModel):
    """Input payload for POST /api/v1/nlp/normalize."""

    model_config = ConfigDict(extra="forbid")

    request_id: str = Field(min_length=1)
    text: str = Field(max_length=5000)
    language_hint: SpokenLanguage | None = None
    include_language_detection: bool = False


class NormalizeResponse(BaseModel):
    """Structured normalization response returning original, display, and search forms."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = "1.0.0"
    request_id: str
    status: str = "SUCCESS"
    normalized: NormalizedTextResult
    language_detection: LanguageDetectionResult | None = None


class AnalyzeRequest(BaseModel):
    """Input payload for POST /api/v1/nlp/analyze."""

    model_config = ConfigDict(extra="forbid")

    request_id: str = Field(min_length=1)
    text: str = Field(min_length=1, max_length=5000)
    language_hint: SpokenLanguage | None = None
    include_language_detection: bool = True


class AnalyzeResponse(BaseModel):
    """Structured Arabic/English linguistic analysis response."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = "1.0.0"
    request_id: str
    status: str = "SUCCESS"
    analysis: LinguisticAnalysisResult
    language_detection: LanguageDetectionResult | None = None


class LanguageTrackCapability(BaseModel):
    """Granular readiness & governance summary per sign-language track."""

    model_config = ConfigDict(extra="forbid")

    sign_language: SignLanguage
    tier: str
    verified_lexicon_available: bool
    lexicon_version: str | None = None
    sign_to_text_operational: bool
    text_to_sign_operational: bool
    production_approved: bool = False


class NLPCapabilitiesResponse(BaseModel):
    """Honest subsystem capability & readiness report (never overclaims readiness)."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = "1.0.0"
    timestamp: datetime
    api_available: bool = True
    nlp_engine_configured: bool
    evidence_registry_available: bool
    provider_status: ComponentReadiness
    grounding_verifier_status: ComponentReadiness
    optional_arabic_morphology_backend: str
    language_tracks: dict[str, LanguageTrackCapability]
    supported_endpoints: list[str]
    production_approved: bool = False


@router.post(
    "/sign-to-text",
    response_model=SignToTextNLPResponse,
    summary="Comprehensive Sign-to-Text NLP translation with Semantic IR & TTS handoff",
    responses={
        400: {"model": StandardErrorResponse},
        404: {"model": StandardErrorResponse},
        422: {"model": StandardErrorResponse},
    },
)
async def nlp_sign_to_text(
    payload: SignToTextNLPRequest,
    engine: SignToTextNLPEngineDep,
) -> SignToTextNLPResponse:
    """Run guarded Sign-to-Text NLP v1 translation."""
    return await engine.translate(payload)


@router.post(
    "/text-to-sign",
    response_model=TextToSignResponse,
    summary="Text-to-Sign NLP translation returning sign grammar order & Avatar IR",
    responses={
        400: {"model": StandardErrorResponse},
        404: {"model": StandardErrorResponse},
        422: {"model": StandardErrorResponse},
    },
)
async def nlp_text_to_sign(
    payload: TextToSignRequest,
    engine: TextToSignEngineDep,
) -> TextToSignResponse:
    """Run guarded Text-to-Sign NLP v1 translation."""
    return await engine.translate(payload)


@router.post(
    "/normalize",
    response_model=NormalizeResponse,
    summary="Conservative deterministic normalization for Arabic (ar-EG/ar-MSA) & English",
    responses={422: {"model": StandardErrorResponse}},
)
async def nlp_normalize(
    payload: NormalizeRequest,
    normalizer: TextNormalizerDep,
) -> NormalizeResponse:
    """Normalize text while preserving distinct Arabic letters and mixed scripts."""
    norm = normalizer.normalize(payload.text, language_hint=payload.language_hint)
    det = (
        TrackManager().detect_spoken_language(payload.text)
        if payload.include_language_detection
        else None
    )
    return NormalizeResponse(
        request_id=payload.request_id,
        normalized=norm,
        language_detection=det,
    )


@router.post(
    "/analyze",
    response_model=AnalyzeResponse,
    summary="Arabic/English semantic, negation, question, entity, and morphology analysis",
    responses={422: {"model": StandardErrorResponse}},
)
async def nlp_analyze(
    payload: AnalyzeRequest,
    analyzer: TextAnalyzerDep,
) -> AnalyzeResponse:
    """Analyze text into tokens, sentences, negation, questions, dates, numbers, and entities."""
    analysis = analyzer.analyze(payload.text, language_hint=payload.language_hint)
    det = (
        TrackManager().detect_spoken_language(payload.text)
        if payload.include_language_detection
        else None
    )
    return AnalyzeResponse(
        request_id=payload.request_id,
        analysis=analysis,
        language_detection=det,
    )


@router.get(
    "/capabilities",
    response_model=NLPCapabilitiesResponse,
    summary="Granular NLP subsystem readiness, evidence status, and track governance",
)
async def nlp_capabilities(
    settings: SettingsDep,
    evidence_registry: EvidenceRegistryDep,
    nlp_provider: NLPProviderDep,
    grounding_verifier: GroundingVerifierDep,
    analyzer: TextAnalyzerDep,
) -> NLPCapabilitiesResponse:
    """Report honest separation between API liveness, evidence availability, provider health, & approval."""
    provider_health = await nlp_provider.health()
    grounding_health = await grounding_verifier.health()

    has_esl = evidence_registry.has_verified_entries(SignLanguage.ESL)
    has_asl = evidence_registry.has_verified_entries(SignLanguage.ASL)
    has_arsl = evidence_registry.has_verified_entries(SignLanguage.ARSL)

    tracks = {
        "ESL": LanguageTrackCapability(
            sign_language=SignLanguage.ESL,
            tier="primary_production",
            verified_lexicon_available=has_esl,
            lexicon_version=evidence_registry.lexicon_version(SignLanguage.ESL),
            sign_to_text_operational=(
                has_esl and grounding_health.status == ComponentStatus.READY
            ),
            text_to_sign_operational=has_esl,
            production_approved=False,
        ),
        "ASL": LanguageTrackCapability(
            sign_language=SignLanguage.ASL,
            tier="secondary_production",
            verified_lexicon_available=has_asl,
            lexicon_version=evidence_registry.lexicon_version(SignLanguage.ASL),
            sign_to_text_operational=(
                has_asl and grounding_health.status == ComponentStatus.READY
            ),
            text_to_sign_operational=has_asl,
            production_approved=False,
        ),
        "ArSL": LanguageTrackCapability(
            sign_language=SignLanguage.ARSL,
            tier="research_only",
            verified_lexicon_available=has_arsl,
            lexicon_version=evidence_registry.lexicon_version(SignLanguage.ARSL),
            sign_to_text_operational=(
                settings.allow_arsl_research_sessions
                and has_arsl
                and grounding_health.status == ComponentStatus.READY
            ),
            text_to_sign_operational=(settings.allow_arsl_research_sessions and has_arsl),
            production_approved=False,
        ),
    }

    return NLPCapabilitiesResponse(
        timestamp=datetime.now(UTC),
        api_available=True,
        nlp_engine_configured=True,
        evidence_registry_available=(has_esl or has_asl or has_arsl),
        provider_status=provider_health,
        grounding_verifier_status=grounding_health,
        optional_arabic_morphology_backend=analyzer.morphology.backend_name,
        language_tracks=tracks,
        supported_endpoints=[
            "/api/v1/nlp/sign-to-text",
            "/api/v1/nlp/text-to-sign",
            "/api/v1/nlp/normalize",
            "/api/v1/nlp/analyze",
            "/api/v1/nlp/capabilities",
        ],
        production_approved=False,
    )
