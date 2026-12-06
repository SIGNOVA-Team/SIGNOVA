"""Health and readiness API endpoints separating API, provider, and capability readiness."""

from __future__ import annotations

from datetime import UTC, datetime

from fastapi import APIRouter

from backend.app.dependencies import (
    EvidenceRegistryDep,
    GroundingVerifierDep,
    NLPProviderDep,
    SettingsDep,
)
from backend.app.schemas.common import SignLanguage
from backend.app.schemas.system import (
    ComponentReadiness,
    ComponentStatus,
    HealthResponse,
    ReadinessResponse,
)

router = APIRouter(tags=["system"])


@router.get("/health", response_model=HealthResponse, summary="Liveness check")
async def get_health(settings: SettingsDep) -> HealthResponse:
    """Return service liveness metadata."""
    return HealthResponse(
        status="ok",
        service=settings.service_name,
        version=settings.service_version,
        environment=settings.environment,
        timestamp=datetime.now(UTC),
    )


@router.get("/ready", response_model=ReadinessResponse, summary="Readiness check")
async def get_readiness(
    settings: SettingsDep,
    nlp_provider: NLPProviderDep,
    grounding_verifier: GroundingVerifierDep,
    evidence_registry: EvidenceRegistryDep,
) -> ReadinessResponse:
    """Report API readiness, provider readiness, and product capability readiness."""
    nlp_readiness = await nlp_provider.health()
    grounding_readiness = await grounding_verifier.health()
    has_esl_evidence = evidence_registry.has_verified_entries(SignLanguage.ESL)
    esl_evidence_readiness = (
        ComponentReadiness(
            status=ComponentStatus.READY,
            detail="Verified ESL semantic evidence loaded.",
        )
        if has_esl_evidence
        else ComponentReadiness(
            status=ComponentStatus.NOT_CONFIGURED,
            detail="No verified ESL lexicon evidence loaded.",
        )
    )

    checks = {
        "session_store": ComponentReadiness(
            status=ComponentStatus.READY,
            detail="In-memory TTL session store active.",
        ),
        "cv_boundary": ComponentReadiness(
            status=ComponentStatus.READY,
            detail="CV integration boundary contract validation active.",
        ),
        "esl_evidence_registry": esl_evidence_readiness,
        "nlp_provider": nlp_readiness,
        "grounding_verifier": grounding_readiness,
        "asr_provider": ComponentReadiness(
            status=ComponentStatus.NOT_CONFIGURED,
            detail="ASR provider not implemented.",
        ),
        "tts_provider": ComponentReadiness(
            status=ComponentStatus.NOT_CONFIGURED,
            detail="TTS provider not implemented.",
        ),
        "sign_generation": ComponentReadiness(
            status=ComponentStatus.NOT_CONFIGURED,
            detail="Sign generation and lexicon planner not implemented.",
        ),
    }

    api_ready = (
        checks["session_store"].status == ComponentStatus.READY
        and checks["cv_boundary"].status == ComponentStatus.READY
    )
    api_status = ComponentStatus.READY if api_ready else ComponentStatus.UNAVAILABLE

    sign_to_text_ready = (
        api_ready
        and nlp_readiness.status == ComponentStatus.READY
        and grounding_readiness.status == ComponentStatus.READY
        and esl_evidence_readiness.status == ComponentStatus.READY
    )
    sign_to_text_status = (
        ComponentStatus.READY if sign_to_text_ready else ComponentStatus.NOT_CONFIGURED
    )

    capabilities = {
        "core_api": ComponentReadiness(
            status=api_status,
            detail="Session management, CV validation, and error/OpenAPI foundation.",
        ),
        "sign_to_text_esl": ComponentReadiness(
            status=sign_to_text_status,
            detail=(
                "ESL -> ar-EG sign-to-text pipeline ready."
                if sign_to_text_ready
                else "Requires verified ESL evidence, NLP provider, and grounding verifier."
            ),
        ),
        "sign_to_speech_esl": ComponentReadiness(
            status=ComponentStatus.NOT_CONFIGURED,
            detail="Requires sign_to_text_esl and TTS provider.",
        ),
        "speech_to_sign_esl": ComponentReadiness(
            status=ComponentStatus.NOT_CONFIGURED,
            detail="Requires ASR provider and sign_generation.",
        ),
    }

    all_required_ready = all(check.status == ComponentStatus.READY for check in checks.values())
    overall_status = "ready" if all_required_ready else "degraded"

    return ReadinessResponse(
        status=overall_status,
        api_status=api_status,
        service=settings.service_name,
        version=settings.service_version,
        timestamp=datetime.now(UTC),
        checks=checks,
        capabilities=capabilities,
    )
