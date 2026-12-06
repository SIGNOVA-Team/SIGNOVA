"""Pydantic v2 contracts for health, readiness, and standardized error envelopes."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class ComponentStatus(StrEnum):
    """Explicit readiness state for backend sub-components and AI providers."""

    READY = "ready"
    NOT_CONFIGURED = "not_configured"
    UNAVAILABLE = "unavailable"


class ComponentReadiness(BaseModel):
    """Readiness status for an individual subsystem."""

    model_config = ConfigDict(extra="forbid")

    status: ComponentStatus
    detail: str


class HealthResponse(BaseModel):
    """Liveness response for GET /api/v1/health."""

    model_config = ConfigDict(extra="forbid")

    status: str = "ok"
    service: str
    version: str
    environment: str
    timestamp: datetime


class ReadinessResponse(BaseModel):
    """Readiness response separating API readiness, provider readiness, and capabilities."""

    model_config = ConfigDict(extra="forbid")

    status: str
    api_status: ComponentStatus
    service: str
    version: str
    timestamp: datetime
    checks: dict[str, ComponentReadiness]
    capabilities: dict[str, ComponentReadiness] = Field(default_factory=dict)


class ErrorDetail(BaseModel):
    """Structured error detail payload."""

    model_config = ConfigDict(extra="forbid")

    error_code: str
    message: str
    retryable: bool = False
    details: dict[str, Any] = Field(default_factory=dict)


class StandardErrorResponse(BaseModel):
    """Canonical error response returned across all REST error handlers."""

    model_config = ConfigDict(extra="forbid")

    request_id: str
    timestamp: datetime
    error: ErrorDetail
