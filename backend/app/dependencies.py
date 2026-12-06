"""FastAPI dependency injection providers."""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, Request

from backend.app.config import BackendSettings
from backend.app.cv_boundary.validator import CVBoundaryService
from backend.app.nlp.arabic_intelligence import ArabicEnglishLanguageAnalyzer
from backend.app.nlp.evidence import EvidenceRegistry
from backend.app.nlp.provider import NLPProvider
from backend.app.nlp.service import SignToTextTranslationService
from backend.app.nlp.sign_to_text import SignToTextNLPEngine
from backend.app.nlp.text_normalization import TextNormalizer
from backend.app.nlp.text_to_sign import TextToSignTranslationEngine
from backend.app.nlp.validator import SemanticGroundingVerifier
from backend.app.sessions.store import SessionStore


def get_app_settings(request: Request) -> BackendSettings:
    """Retrieve active BackendSettings from FastAPI app state."""
    return request.app.state.settings


def get_session_store(request: Request) -> SessionStore:
    """Retrieve active SessionStore from FastAPI app state."""
    return request.app.state.session_store


def get_cv_boundary_service(request: Request) -> CVBoundaryService:
    """Retrieve active CVBoundaryService from FastAPI app state."""
    return request.app.state.cv_boundary


def get_evidence_registry(request: Request) -> EvidenceRegistry:
    """Retrieve active EvidenceRegistry from FastAPI app state."""
    return request.app.state.evidence_registry


def get_nlp_provider(request: Request) -> NLPProvider:
    """Retrieve active NLPProvider from FastAPI app state."""
    return request.app.state.nlp_provider


def get_sign_to_text_service(request: Request) -> SignToTextTranslationService:
    """Retrieve active SignToTextTranslationService from FastAPI app state."""
    return request.app.state.sign_to_text_service


def get_grounding_verifier(request: Request) -> SemanticGroundingVerifier:
    """Retrieve active SemanticGroundingVerifier from FastAPI app state."""
    return request.app.state.grounding_verifier


def get_sign_to_text_nlp_engine(request: Request) -> SignToTextNLPEngine:
    """Retrieve active SignToTextNLPEngine from FastAPI app state."""
    return request.app.state.sign_to_text_nlp_engine


def get_text_to_sign_engine(request: Request) -> TextToSignTranslationEngine:
    """Retrieve active TextToSignTranslationEngine from FastAPI app state."""
    return request.app.state.text_to_sign_engine


def get_text_normalizer(request: Request) -> TextNormalizer:
    """Retrieve active TextNormalizer from FastAPI app state."""
    return request.app.state.text_normalizer


def get_text_analyzer(request: Request) -> ArabicEnglishLanguageAnalyzer:
    """Retrieve active ArabicEnglishLanguageAnalyzer from FastAPI app state."""
    return request.app.state.text_analyzer


SettingsDep = Annotated[BackendSettings, Depends(get_app_settings)]
SessionStoreDep = Annotated[SessionStore, Depends(get_session_store)]
CVBoundaryDep = Annotated[CVBoundaryService, Depends(get_cv_boundary_service)]
EvidenceRegistryDep = Annotated[EvidenceRegistry, Depends(get_evidence_registry)]
NLPProviderDep = Annotated[NLPProvider, Depends(get_nlp_provider)]
GroundingVerifierDep = Annotated[SemanticGroundingVerifier, Depends(get_grounding_verifier)]
SignToTextServiceDep = Annotated[SignToTextTranslationService, Depends(get_sign_to_text_service)]
SignToTextNLPEngineDep = Annotated[SignToTextNLPEngine, Depends(get_sign_to_text_nlp_engine)]
TextToSignEngineDep = Annotated[TextToSignTranslationEngine, Depends(get_text_to_sign_engine)]
TextNormalizerDep = Annotated[TextNormalizer, Depends(get_text_normalizer)]
TextAnalyzerDep = Annotated[ArabicEnglishLanguageAnalyzer, Depends(get_text_analyzer)]
