"""Versioned API v1 router."""

from fastapi import APIRouter

from backend.app.api.routes import health, nlp, sessions, translation

api_v1_router = APIRouter()
api_v1_router.include_router(health.router)
api_v1_router.include_router(sessions.router)
api_v1_router.include_router(translation.router)
api_v1_router.include_router(nlp.router)
