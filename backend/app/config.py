"""Environment-driven backend configuration with safe secret handling."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class BackendSettings(BaseSettings):
    """Application settings loaded from environment variables (SIGNOVA_ prefix)."""

    model_config = SettingsConfigDict(
        env_prefix="SIGNOVA_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    service_name: str = "signova-backend"
    service_version: str = "0.1.0"
    environment: Literal["development", "test", "staging", "production"] = "development"
    api_v1_prefix: str = "/api/v1"

    host: str = "127.0.0.1"
    port: int = Field(default=8000, ge=1, le=65535)
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"

    cors_origins: list[str] = Field(
        default_factory=lambda: ["http://localhost:5173", "http://127.0.0.1:5173"]
    )
    cors_allow_credentials: bool = False

    session_ttl_seconds: int = Field(default=900, ge=1, le=86400)
    session_max_context_turns: int = Field(default=10, ge=1, le=100)

    cv_acceptance_threshold: float = Field(default=0.70, ge=0.0, le=1.0)
    allow_arsl_research_sessions: bool = False

    # External service / provider secrets (masked by SecretStr, optional until Phase 2+)
    cv_service_auth_secret: SecretStr | None = None
    nlp_provider_api_key: SecretStr | None = None
    asr_provider_api_key: SecretStr | None = None
    tts_provider_api_key: SecretStr | None = None

    @field_validator("cors_origins", mode="before")
    @classmethod
    def _parse_cors_origins(cls, value: object) -> list[str]:
        if isinstance(value, str):
            return [origin.strip() for origin in value.split(",") if origin.strip()]
        if isinstance(value, list):
            return [str(origin).strip() for origin in value if str(origin).strip()]
        raise ValueError("cors_origins must be a list of origins or a comma-separated string.")

    @field_validator("cors_origins")
    @classmethod
    def _validate_cors_origins(cls, origins: list[str]) -> list[str]:
        for origin in origins:
            if origin == "*":
                raise ValueError(
                    "Wildcard '*' is disallowed in cors_origins; specify explicit origins."
                )
        return origins

    @model_validator(mode="after")
    def _validate_production_safety(self) -> BackendSettings:
        if self.environment == "production":
            if not self.cors_origins:
                raise ValueError("Production environment requires explicit HTTPS cors_origins.")
            for origin in self.cors_origins:
                if not origin.startswith("https://"):
                    raise ValueError(
                        "Production cors_origins must use https:// (insecure origin rejected)."
                    )
            if self.allow_arsl_research_sessions:
                raise ValueError("allow_arsl_research_sessions must remain False in production.")
        return self

    def redacted_summary(self) -> dict[str, object]:
        """Return non-sensitive runtime settings for diagnostics and startup logs."""
        return {
            "service_name": self.service_name,
            "service_version": self.service_version,
            "environment": self.environment,
            "api_v1_prefix": self.api_v1_prefix,
            "log_level": self.log_level,
            "cors_origins": list(self.cors_origins),
            "session_ttl_seconds": self.session_ttl_seconds,
            "session_max_context_turns": self.session_max_context_turns,
            "cv_acceptance_threshold": self.cv_acceptance_threshold,
            "secrets_configured": {
                "cv_service_auth_secret": self.cv_service_auth_secret is not None,
                "nlp_provider_api_key": self.nlp_provider_api_key is not None,
                "asr_provider_api_key": self.asr_provider_api_key is not None,
                "tts_provider_api_key": self.tts_provider_api_key is not None,
            },
        }


@lru_cache(maxsize=1)
def get_settings() -> BackendSettings:
    """Return cached BackendSettings instance."""
    return BackendSettings()
