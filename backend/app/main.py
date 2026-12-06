"""FastAPI application factory, lifespan management, and correlation middleware."""

from __future__ import annotations

import logging
import re
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.base import BaseHTTPMiddleware

from backend.app.api.router import api_v1_router
from backend.app.config import BackendSettings, get_settings
from backend.app.cv_boundary.validator import CVBoundaryService
from backend.app.errors import register_exception_handlers
from backend.app.logging import (
    configure_logging,
    reset_correlation_id,
    set_correlation_id,
)
from backend.app.nlp.arabic_intelligence import ArabicEnglishLanguageAnalyzer
from backend.app.nlp.evidence import EvidenceRegistry, InMemoryEvidenceRegistry
from backend.app.nlp.provider import NLPProvider, build_nlp_provider_from_env
from backend.app.nlp.service import SignToTextTranslationService
from backend.app.nlp.sign_to_text import SignToTextNLPEngine
from backend.app.nlp.text_normalization import TextNormalizer
from backend.app.nlp.text_to_sign import TextToSignTranslationEngine
from backend.app.nlp.validator import SemanticGroundingVerifier, UnconfiguredGroundingVerifier
from backend.app.sessions.store import InMemorySessionStore, SessionStore

_REQUEST_ID_PATTERN = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")


class RequestCorrelationMiddleware(BaseHTTPMiddleware):
    """Attach a validated correlation ID and emit structured access logs per request."""

    def __init__(self, app: FastAPI, *, logger_name: str = "signova.backend") -> None:
        super().__init__(app)
        self._logger_name = logger_name

    async def dispatch(
        self,
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        incoming_id = request.headers.get("X-Request-ID", "").strip()
        request_id = incoming_id if _REQUEST_ID_PATTERN.fullmatch(incoming_id) else uuid4().hex
        token = set_correlation_id(request_id)
        start = time.perf_counter()
        status_code = 500
        try:
            response = await call_next(request)
            status_code = response.status_code
        finally:
            duration_ms = round((time.perf_counter() - start) * 1000.0, 2)
            logger = logging.getLogger(self._logger_name)
            logger.info(
                "HTTP request processed",
                extra={
                    "method": request.method,
                    "path": request.url.path,
                    "status_code": status_code,
                    "duration_ms": duration_ms,
                },
            )
            reset_correlation_id(token)
        response.headers["X-Request-ID"] = request_id
        return response


def create_app(
    *,
    settings: BackendSettings | None = None,
    session_store: SessionStore | None = None,
    cv_boundary: CVBoundaryService | None = None,
    evidence_registry: EvidenceRegistry | None = None,
    nlp_provider: NLPProvider | None = None,
    grounding_verifier: SemanticGroundingVerifier | None = None,
) -> FastAPI:
    """Construct and configure the SIGNOVA FastAPI backend application."""
    resolved_settings = settings or get_settings()
    logger = configure_logging(
        resolved_settings.log_level,
        include_tracebacks=(resolved_settings.environment != "production"),
    )

    is_test_env = resolved_settings.environment == "test"
    resolved_store = session_store or InMemorySessionStore(
        ttl_seconds=resolved_settings.session_ttl_seconds,
        max_context_turns=resolved_settings.session_max_context_turns,
    )
    resolved_cv = cv_boundary or CVBoundaryService(
        acceptance_threshold=resolved_settings.cv_acceptance_threshold,
        allow_arsl_research=resolved_settings.allow_arsl_research_sessions,
    )
    resolved_registry = evidence_registry or InMemoryEvidenceRegistry(
        allow_test_fixtures=is_test_env
    )
    resolved_nlp_provider = nlp_provider or build_nlp_provider_from_env()
    resolved_grounding_verifier = grounding_verifier or UnconfiguredGroundingVerifier()
    resolved_translation_service = SignToTextTranslationService(
        cv_boundary=resolved_cv,
        session_store=resolved_store,
        evidence_registry=resolved_registry,
        nlp_provider=resolved_nlp_provider,
        grounding_verifier=resolved_grounding_verifier,
        allow_test_fixtures=is_test_env,
        allow_arsl_research=resolved_settings.allow_arsl_research_sessions,
    )
    resolved_text_normalizer = TextNormalizer()
    resolved_text_analyzer = ArabicEnglishLanguageAnalyzer(normalizer=resolved_text_normalizer)
    resolved_nlp_s2t_engine = SignToTextNLPEngine(
        cv_boundary=resolved_cv,
        evidence_registry=resolved_registry,
        nlp_provider=resolved_nlp_provider,
        session_store=resolved_store,
        grounding_verifier=resolved_grounding_verifier,
        allow_test_fixtures=is_test_env,
        allow_arsl_research=resolved_settings.allow_arsl_research_sessions,
    )
    resolved_nlp_t2s_engine = TextToSignTranslationEngine(
        evidence_registry=resolved_registry,
        session_store=resolved_store,
        normalizer=resolved_text_normalizer,
        analyzer=resolved_text_analyzer,
        allow_arsl_research=resolved_settings.allow_arsl_research_sessions,
    )

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI) -> AsyncIterator[None]:
        app_instance.state.settings = resolved_settings
        app_instance.state.session_store = resolved_store
        app_instance.state.cv_boundary = resolved_cv
        app_instance.state.evidence_registry = resolved_registry
        app_instance.state.nlp_provider = resolved_nlp_provider
        app_instance.state.grounding_verifier = resolved_grounding_verifier
        app_instance.state.sign_to_text_service = resolved_translation_service
        app_instance.state.sign_to_text_nlp_engine = resolved_nlp_s2t_engine
        app_instance.state.text_to_sign_engine = resolved_nlp_t2s_engine
        app_instance.state.text_normalizer = resolved_text_normalizer
        app_instance.state.text_analyzer = resolved_text_analyzer
        logger.info(
            "SIGNOVA backend started",
            extra={"config": resolved_settings.redacted_summary()},
        )
        yield
        purged = await app_instance.state.session_store.purge_expired()
        logger.info("SIGNOVA backend shutting down", extra={"purged_sessions": purged})

    app = FastAPI(
        title="SIGNOVA Backend Core API",
        description=(
            "Platform foundation for SIGNOVA (Primary: ESL <-> Egyptian Arabic ar-EG; "
            "Secondary: ASL <-> English; isolated ArSL research tagging per ADR-001)."
        ),
        version=resolved_settings.service_version,
        openapi_url="/openapi.json",
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )

    # Pre-populate state for non-lifespan direct inspection while lifespan refreshes cleanly.
    app.state.settings = resolved_settings
    app.state.session_store = resolved_store
    app.state.cv_boundary = resolved_cv
    app.state.evidence_registry = resolved_registry
    app.state.nlp_provider = resolved_nlp_provider
    app.state.grounding_verifier = resolved_grounding_verifier
    app.state.sign_to_text_service = resolved_translation_service
    app.state.sign_to_text_nlp_engine = resolved_nlp_s2t_engine
    app.state.text_to_sign_engine = resolved_nlp_t2s_engine
    app.state.text_normalizer = resolved_text_normalizer
    app.state.text_analyzer = resolved_text_analyzer

    app.add_middleware(
        CORSMiddleware,
        allow_origins=resolved_settings.cors_origins,
        allow_credentials=resolved_settings.cors_allow_credentials,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "Authorization", "X-Request-ID"],
    )
    app.add_middleware(RequestCorrelationMiddleware)

    register_exception_handlers(app)
    app.include_router(api_v1_router, prefix=resolved_settings.api_v1_prefix)

    frontend_dir = Path(__file__).resolve().parents[2] / "frontend"
    if frontend_dir.is_dir():
        app.mount("/app", StaticFiles(directory=str(frontend_dir), html=True), name="frontend")

        @app.get("/", include_in_schema=False)
        async def _root_redirect() -> RedirectResponse:
            return RedirectResponse(url="/app/")

    return app


app = create_app()
