"""Centralized domain exceptions and FastAPI error response handlers."""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from typing import Any

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from backend.app.logging import get_correlation_id
from backend.app.schemas.system import ErrorDetail, StandardErrorResponse

logger = logging.getLogger("signova.backend")


class SignovaError(Exception):
    """Base exception mapped to StandardErrorResponse."""

    def __init__(
        self,
        *,
        status_code: int,
        error_code: str,
        message: str,
        retryable: bool = False,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.error_code = error_code
        self.message = message
        self.retryable = retryable
        self.details = details or {}


class SessionNotFoundError(SignovaError):
    """Raised when a session does not exist or has expired."""

    def __init__(self, session_id: str) -> None:
        super().__init__(
            status_code=status.HTTP_404_NOT_FOUND,
            error_code="SESSION_NOT_FOUND",
            message=f"Session '{session_id}' was not found or has expired.",
            retryable=False,
            details={"session_id": session_id},
        )


class LanguageBoundaryError(SignovaError):
    """Raised when ADR-001 sign-language separation rules are violated."""

    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="LANGUAGE_BOUNDARY_VIOLATION",
            message=message,
            retryable=False,
            details=details,
        )


class CVPayloadValidationError(SignovaError):
    """Raised when a CV integration payload violates boundary invariants."""

    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            error_code="CV_PAYLOAD_INVALID",
            message=message,
            retryable=False,
            details=details,
        )


class ProviderNotConfiguredError(SignovaError):
    """Raised when an unconfigured downstream ML/AI provider is invoked."""

    def __init__(self, provider_name: str) -> None:
        super().__init__(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            error_code="PROVIDER_NOT_CONFIGURED",
            message=f"Provider '{provider_name}' is not configured in this deployment.",
            retryable=False,
            details={"provider": provider_name},
        )


class InvalidTranslationDirectionError(SignovaError):
    """Raised when a translation route receives an incompatible direction."""

    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            error_code="INVALID_TRANSLATION_DIRECTION",
            message=message,
            retryable=False,
            details=details,
        )


def build_error_response(
    *,
    status_code: int,
    error_code: str,
    message: str,
    retryable: bool = False,
    details: dict[str, Any] | None = None,
) -> JSONResponse:
    """Serialize a StandardErrorResponse with the active correlation ID."""
    request_id = get_correlation_id()
    body = StandardErrorResponse(
        request_id=request_id,
        timestamp=datetime.now(UTC),
        error=ErrorDetail(
            error_code=error_code,
            message=message,
            retryable=retryable,
            details=details or {},
        ),
    )
    return JSONResponse(
        status_code=status_code,
        content=body.model_dump(mode="json"),
        headers={"X-Request-ID": request_id},
    )


def register_exception_handlers(app: FastAPI) -> None:
    """Attach centralized exception handlers to the FastAPI application."""

    @app.exception_handler(SignovaError)
    async def _handle_signova_error(_request: Request, exc: SignovaError) -> JSONResponse:
        return build_error_response(
            status_code=exc.status_code,
            error_code=exc.error_code,
            message=exc.message,
            retryable=exc.retryable,
            details=exc.details,
        )

    @app.exception_handler(RequestValidationError)
    async def _handle_validation_error(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        sanitized_errors = [
            {
                "loc": [str(part) for part in err.get("loc", ())],
                "msg": str(err.get("msg", "Invalid value")),
                "type": str(err.get("type", "validation_error")),
            }
            for err in exc.errors()
        ]
        return build_error_response(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            error_code="VALIDATION_ERROR",
            message="Request validation failed.",
            retryable=False,
            details={"errors": sanitized_errors},
        )

    @app.exception_handler(StarletteHTTPException)
    async def _handle_http_exception(
        _request: Request, exc: StarletteHTTPException
    ) -> JSONResponse:
        return build_error_response(
            status_code=exc.status_code,
            error_code=f"HTTP_{exc.status_code}",
            message=str(exc.detail),
            retryable=exc.status_code >= 500,
        )

    @app.exception_handler(Exception)
    async def _handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        logger.error(
            "Unhandled server exception",
            extra={
                "path": request.url.path,
                "method": request.method,
                "error_category": "internal_server_error",
                "exception_type": type(exc).__name__,
            },
        )
        return build_error_response(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="INTERNAL_SERVER_ERROR",
            message="An internal server error occurred.",
            retryable=True,
        )
