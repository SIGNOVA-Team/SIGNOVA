"""Unit tests for configuration secret redaction, structured logging, and error handling."""

from __future__ import annotations

import json
import logging

import pytest
from pydantic import ValidationError

from backend.app.config import BackendSettings
from backend.app.logging import JsonFormatter, reset_correlation_id, set_correlation_id


def test_settings_redact_secrets_and_reject_wildcard_cors() -> None:
    dummy_secret = "".join(["sample-", "secret-", "fixture"])
    settings = BackendSettings(
        nlp_provider_api_key=dummy_secret,
        cors_origins="http://localhost:5173, https://app.signova.local",
    )
    summary = settings.redacted_summary()
    serialized = json.dumps(summary)

    assert dummy_secret not in serialized
    assert summary["secrets_configured"] == {
        "cv_service_auth_secret": False,
        "nlp_provider_api_key": True,
        "asr_provider_api_key": False,
        "tts_provider_api_key": False,
    }
    assert settings.cors_origins == ["http://localhost:5173", "https://app.signova.local"]

    with pytest.raises(ValidationError, match="Wildcard"):
        BackendSettings(cors_origins=["*"])


def test_json_formatter_includes_correlation_id() -> None:
    formatter = JsonFormatter()
    token = set_correlation_id("corr-abc-123")
    try:
        record = logging.LogRecord(
            name="signova.backend",
            level=logging.INFO,
            pathname=__file__,
            lineno=1,
            msg="Test log event",
            args=(),
            exc_info=None,
        )
        formatted = json.loads(formatter.format(record))
    finally:
        reset_correlation_id(token)

    assert formatted["request_id"] == "corr-abc-123"
    assert formatted["message"] == "Test log event"
    assert formatted["level"] == "INFO"


def test_json_formatter_redacts_secrets_and_raw_media() -> None:
    formatter = JsonFormatter()
    record = logging.LogRecord(
        name="signova.backend",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="Boundary event",
        args=(),
        exc_info=None,
    )
    record.api_key = "leak_candidate"
    record.audio_bytes = b"raw-pcm"
    record.payload = {"video_frame": "base64...", "safe_field": "ok"}

    formatted = json.loads(formatter.format(record))
    assert formatted["api_key"] == "[REDACTED]"
    assert formatted["audio_bytes"] == "[REDACTED]"
    assert formatted["payload"]["video_frame"] == "[REDACTED]"
    assert formatted["payload"]["safe_field"] == "ok"


def test_json_formatter_scrubs_secrets_in_messages_and_suppresses_tracebacks() -> None:
    formatter_prod = JsonFormatter(include_tracebacks=False)
    synthetic_bearer = "Bearer " + "synthetic_header_val_98765"
    synthetic_sk = "sk-" + "synthetic_key_abcdef123456"

    try:
        raise RuntimeError(f"upstream failed with {synthetic_bearer} and {synthetic_sk}")
    except RuntimeError as exc:
        record = logging.LogRecord(
            name="signova.backend",
            level=logging.ERROR,
            pathname=__file__,
            lineno=1,
            msg=f"Call failed: Authorization: {synthetic_bearer}",
            args=(),
            exc_info=(type(exc), exc, exc.__traceback__),
        )
        record.provider_id = "test_provider"
        record.error_category = "provider_error"
        formatted = json.loads(formatter_prod.format(record))

    assert synthetic_bearer not in json.dumps(formatted)
    assert synthetic_sk not in json.dumps(formatted)
    assert "exception" not in formatted
    assert formatted["exception_type"] == "RuntimeError"
    assert formatted["provider_id"] == "test_provider"
    assert formatted["error_category"] == "provider_error"


def test_production_config_enforces_safe_defaults() -> None:
    default_settings = BackendSettings()
    assert default_settings.allow_arsl_research_sessions is False
    assert default_settings.cors_allow_credentials is False

    with pytest.raises(ValidationError, match="https://"):
        BackendSettings(
            environment="production",
            cors_origins=["http://insecure.example.com"],
        )

    with pytest.raises(ValidationError, match="allow_arsl_research_sessions"):
        BackendSettings(
            environment="production",
            cors_origins=["https://app.signova.example"],
            allow_arsl_research_sessions=True,
        )

    prod_ok = BackendSettings(
        environment="production",
        cors_origins=["https://app.signova.example"],
    )
    assert prod_ok.allow_arsl_research_sessions is False
