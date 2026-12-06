"""Structured JSON logging, correlation IDs, and secret/media scrubbing."""

from __future__ import annotations

import contextvars
import json
import logging
import re
from datetime import UTC, datetime
from typing import Any

_REQUEST_ID_CTX: contextvars.ContextVar[str] = contextvars.ContextVar(
    "signova_request_id", default="-"
)


def get_correlation_id() -> str:
    """Return the active request correlation ID from context."""
    return _REQUEST_ID_CTX.get()


def set_correlation_id(request_id: str) -> contextvars.Token[str]:
    """Bind a request correlation ID to the current async execution context."""
    return _REQUEST_ID_CTX.set(request_id)


def reset_correlation_id(token: contextvars.Token[str]) -> None:
    """Restore the previous correlation ID token."""
    _REQUEST_ID_CTX.reset(token)


_REDACTED_KEY_MARKERS = (
    "secret",
    "token",
    "api_key",
    "apikey",
    "password",
    "authorization",
    "auth_header",
    "audio",
    "video",
    "frame",
    "raw_media",
)

_SECRET_VALUE_PATTERNS = (
    re.compile(r"(Bearer\s+)[A-Za-z0-9._\-~+/=]{6,}", re.IGNORECASE),
    re.compile(
        r"((?:api[_-]?key|secret|token|password|authorization)\s*[:=]\s*['\"]?)([^\s'\",;]{4,})",
        re.IGNORECASE,
    ),
    re.compile(r"\bsk-[A-Za-z0-9_\-]{8,}\b"),
    re.compile(r"\bAIzaSy[A-Za-z0-9_\-]{10,}\b"),
    re.compile(r"\bghp_[A-Za-z0-9]{10,}\b"),
)


def scrub_sensitive_text(text: str) -> str:
    """Redact credential-like patterns from free-form log strings or tracebacks."""
    scrubbed = text
    scrubbed = _SECRET_VALUE_PATTERNS[0].sub(r"\1[REDACTED]", scrubbed)
    scrubbed = _SECRET_VALUE_PATTERNS[1].sub(r"\1[REDACTED]", scrubbed)
    for pattern in _SECRET_VALUE_PATTERNS[2:]:
        scrubbed = pattern.sub("[REDACTED]", scrubbed)
    return scrubbed


def _is_sensitive_or_media_key(key: str) -> bool:
    lowered = key.lower()
    return any(marker in lowered for marker in _REDACTED_KEY_MARKERS)


def _redact_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            str(k): ("[REDACTED]" if _is_sensitive_or_media_key(str(k)) else _redact_value(v))
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [_redact_value(item) for item in value]
    if isinstance(value, tuple):
        return [_redact_value(item) for item in value]
    if isinstance(value, str):
        return scrub_sensitive_text(value)
    return value


class JsonFormatter(logging.Formatter):
    """Format log records as single-line JSON objects without leaking secrets or media."""

    def __init__(self, *, include_tracebacks: bool = False) -> None:
        super().__init__()
        self.include_tracebacks = include_tracebacks

    _RESERVED_FIELDS = {
        "name",
        "msg",
        "args",
        "levelname",
        "levelno",
        "pathname",
        "filename",
        "module",
        "exc_info",
        "exc_text",
        "stack_info",
        "lineno",
        "funcName",
        "created",
        "msecs",
        "relativeCreated",
        "thread",
        "threadName",
        "processName",
        "process",
        "message",
        "asctime",
    }

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "request_id": get_correlation_id(),
            "message": scrub_sensitive_text(record.getMessage()),
        }
        for key, value in record.__dict__.items():
            if key not in self._RESERVED_FIELDS and not key.startswith("_"):
                if _is_sensitive_or_media_key(key):
                    payload[key] = "[REDACTED]"
                else:
                    payload[key] = _redact_value(value)
        if record.exc_info:
            exc_type = record.exc_info[0]
            payload["exception_type"] = exc_type.__name__ if exc_type is not None else "Exception"
            if self.include_tracebacks:
                payload["exception"] = scrub_sensitive_text(self.formatException(record.exc_info))
        return json.dumps(payload, default=str, ensure_ascii=False)


def configure_logging(
    level: str = "INFO",
    *,
    include_tracebacks: bool = False,
) -> logging.Logger:
    """Configure root/application structured JSON logger."""
    logger = logging.getLogger("signova.backend")
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    logger.propagate = False

    formatter = JsonFormatter(include_tracebacks=include_tracebacks)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    else:
        for handler in logger.handlers:
            handler.setFormatter(formatter)

    return logger
