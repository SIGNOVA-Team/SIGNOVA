"""Vendor-neutral NLP/LLM provider protocol, env-driven OpenAI-compatible adapter, and unconfigured default."""

from __future__ import annotations

import json
import logging
import re
import time
from enum import StrEnum
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from backend.app.nlp.evidence import GlossEvidenceEntry
from backend.app.nlp.normalization import NormalizedGlossToken
from backend.app.schemas.common import LanguagePair, SpokenLanguage
from backend.app.schemas.cv import UnitConfidence
from backend.app.schemas.session import ContextTurn
from backend.app.schemas.system import ComponentReadiness, ComponentStatus

logger = logging.getLogger("signova.nlp.provider")

_PROMPT_INJECTION_RE = re.compile(
    r"(?:ignore\s+previous\s+instructions|system\s+prompt|you\s+are\s+now|bypass\s+verification)",
    re.IGNORECASE,
)


class NLPGenerationStatus(StrEnum):
    """Explicit generation outcomes emitted by an NLPProvider."""

    TRANSLATED = "translated"
    NOT_CONFIGURED = "not_configured"
    UNAVAILABLE = "unavailable"
    ABSTAINED = "abstained"


class NLPProviderEnvConfig(BaseSettings):
    """Environment-driven NLP provider settings using explicit NLP_* variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    nlp_provider: str = "not_configured"
    nlp_model: str | None = None
    nlp_base_url: str | None = None
    nlp_api_key: SecretStr | None = None
    nlp_request_timeout: float = Field(default=5.0, gt=0.0, le=60.0)
    nlp_max_output_tokens: int = Field(default=256, ge=16, le=4096)
    nlp_external_provider_enabled: bool = False


class NLPProviderConfig(BaseModel):
    """Provider configuration without vendor lock-in or embedded credentials."""

    model_config = ConfigDict(extra="forbid")

    provider_name: str = Field(default="not_configured", min_length=1)
    model_id: str | None = None
    model_version: str | None = None
    base_url: str | None = None
    external_provider_enabled: bool = False
    timeout_seconds: float = Field(default=5.0, gt=0.0, le=60.0)
    max_output_tokens: int = Field(default=256, ge=16, le=4096)
    max_retries: int = Field(default=1, ge=0, le=3)
    max_context_turns: int = Field(default=5, ge=0, le=50)
    temperature: float = Field(default=0.0, ge=0.0, le=1.0)
    target_spoken_languages: list[SpokenLanguage] = Field(
        default_factory=lambda: [SpokenLanguage.AR_EG, SpokenLanguage.EN]
    )


class NLPProviderRequest(BaseModel):
    """Grounded generation payload containing verified semantic evidence and bounded context."""

    model_config = ConfigDict(extra="forbid")

    request_id: str = Field(min_length=1)
    session_id: str = Field(min_length=1)
    language_pair: LanguagePair
    normalized_glosses: list[NormalizedGlossToken] = Field(min_length=1)
    semantic_evidence: list[GlossEvidenceEntry] = Field(min_length=1)
    context_history: list[ContextTurn] = Field(default_factory=list)
    target_register: str = Field(min_length=1)


class NLPProviderResult(BaseModel):
    """Structured output returned by an NLPProvider."""

    model_config = ConfigDict(extra="forbid")

    provider_name: str = Field(min_length=1)
    model_version: str | None = None
    status: NLPGenerationStatus
    generated_text: str | None = None
    supported_concept_ids: list[str] = Field(default_factory=list)
    confidence: UnitConfidence | None = None
    latency_ms: float | None = Field(default=None, ge=0.0)
    detail: str | None = None


@runtime_checkable
class NLPProvider(Protocol):
    """Protocol implemented by all SIGNOVA NLP/LLM translation providers."""

    @property
    def config(self) -> NLPProviderConfig: ...

    async def health(self) -> ComponentReadiness: ...

    async def generate(self, request: NLPProviderRequest) -> NLPProviderResult: ...


class NotConfiguredNLPProvider:
    """Explicit unconfigured NLP provider that never fabricates translations."""

    def __init__(self, config: NLPProviderConfig | None = None) -> None:
        self._config = config or NLPProviderConfig(provider_name="not_configured")

    @property
    def config(self) -> NLPProviderConfig:
        return self._config

    async def health(self) -> ComponentReadiness:
        return ComponentReadiness(
            status=ComponentStatus.NOT_CONFIGURED,
            detail="No NLP/LLM provider configured; awaiting validated ESL model selection.",
        )

    async def generate(self, request: NLPProviderRequest) -> NLPProviderResult:
        _ = request
        return NLPProviderResult(
            provider_name=self._config.provider_name,
            model_version=self._config.model_version,
            status=NLPGenerationStatus.NOT_CONFIGURED,
            generated_text=None,
            supported_concept_ids=[],
            confidence=None,
            latency_ms=0.0,
            detail="NLP/LLM translation provider is not configured.",
        )


def _sanitize_provider_messages(request: NLPProviderRequest) -> list[dict[str, str]]:
    """Construct strict JSON-only prompt containing ONLY verified concepts & gloss tokens.

    Never sends video, audio, raw keypoints, personal PII, or prompt-injection payloads.
    """
    verified_concepts = [
        {
            "concept_id": entry.concept.concept_id,
            "gloss": entry.normalized_gloss,
            "meanings": {
                m.spoken_language.value: m.meaning_text
                for m in entry.meanings
                if not _PROMPT_INJECTION_RE.search(m.meaning_text)
            },
        }
        for entry in request.semantic_evidence
    ]
    bounded_context = [
        {
            "glosses": turn.glosses,
            "text": turn.text,
        }
        for turn in request.context_history[-3:]
        if turn.confirmed and (not turn.text or not _PROMPT_INJECTION_RE.search(turn.text))
    ]
    system_msg = (
        "You are a strictly grounded sign-to-text realizer for SIGNOVA. "
        "Generate natural text ONLY from the provided verified_concepts. "
        "Do NOT invent facts, concepts, numbers, or sign meanings. "
        "Return strict JSON matching schema: "
        '{"translated_text": string, "supported_concept_ids": [string], "abstain": boolean}.'
    )
    user_payload = json.dumps(
        {
            "request_id": request.request_id,
            "target_register": request.target_register,
            "target_spoken_language": request.language_pair.spoken_language.value,
            "gloss_sequence": [tok.normalized_gloss for tok in request.normalized_glosses],
            "verified_concepts": verified_concepts,
            "confirmed_context": bounded_context,
        },
        ensure_ascii=False,
    )
    return [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_payload},
    ]


class OpenAICompatibleNLPProvider:
    """Optional OpenAI-compatible HTTP chat-completions adapter (disabled by default)."""

    def __init__(
        self,
        *,
        config: NLPProviderConfig,
        api_key: SecretStr | None = None,
        http_client: Any | None = None,
    ) -> None:
        self._config = config
        self._api_key = api_key
        self._http_client = http_client

    @property
    def config(self) -> NLPProviderConfig:
        return self._config

    def _is_ready_for_calls(self) -> bool:
        return (
            self._config.external_provider_enabled
            and bool(self._config.base_url)
            and bool(self._config.model_id)
            and self._api_key is not None
            and bool(self._api_key.get_secret_value().strip())
        )

    async def health(self) -> ComponentReadiness:
        if not self._config.external_provider_enabled:
            return ComponentReadiness(
                status=ComponentStatus.NOT_CONFIGURED,
                detail="External NLP provider transmission is disabled by policy (default).",
            )
        if not self._is_ready_for_calls():
            return ComponentReadiness(
                status=ComponentStatus.NOT_CONFIGURED,
                detail="External NLP provider enabled but base_url, model_id, or API key is missing.",
            )
        return ComponentReadiness(
            status=ComponentStatus.READY,
            detail=f"Optional OpenAI-compatible provider '{self._config.provider_name}' configured.",
        )

    async def generate(self, request: NLPProviderRequest) -> NLPProviderResult:
        if not self._config.external_provider_enabled or not self._is_ready_for_calls():
            return NLPProviderResult(
                provider_name=self._config.provider_name,
                model_version=self._config.model_version or self._config.model_id,
                status=NLPGenerationStatus.NOT_CONFIGURED,
                detail="External NLP provider is disabled or missing required credentials/endpoint.",
            )

        try:
            import httpx
        except ImportError:
            return NLPProviderResult(
                provider_name=self._config.provider_name,
                model_version=self._config.model_id,
                status=NLPGenerationStatus.UNAVAILABLE,
                detail="httpx dependency is required for external HTTP provider calls.",
            )

        endpoint = f"{str(self._config.base_url).rstrip('/')}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self._api_key.get_secret_value() if self._api_key else ''}",
            "Content-Type": "application/json",
            "X-Request-ID": request.request_id,
        }
        body = {
            "model": self._config.model_id,
            "temperature": self._config.temperature,
            "max_tokens": self._config.max_output_tokens,
            "response_format": {"type": "json_object"},
            "messages": _sanitize_provider_messages(request),
        }

        start = time.perf_counter()
        last_error = "provider_unavailable"
        attempts = self._config.max_retries + 1

        for attempt in range(attempts):
            try:
                if self._http_client is not None:
                    resp = await self._http_client.post(
                        endpoint,
                        headers=headers,
                        json=body,
                        timeout=self._config.timeout_seconds,
                    )
                else:
                    async with httpx.AsyncClient(timeout=self._config.timeout_seconds) as client:
                        resp = await client.post(endpoint, headers=headers, json=body)

                latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
                if resp.status_code in (429, 500, 502, 503, 504) and attempt + 1 < attempts:
                    last_error = f"provider_http_{resp.status_code}"
                    continue
                if resp.status_code != 200:
                    return NLPProviderResult(
                        provider_name=self._config.provider_name,
                        model_version=self._config.model_version or self._config.model_id,
                        status=NLPGenerationStatus.UNAVAILABLE,
                        latency_ms=latency_ms,
                        detail=f"provider_http_{resp.status_code}",
                    )
                return self._parse_http_json(resp.json(), latency_ms=latency_ms)
            except TimeoutError:
                last_error = "provider_timeout"
            except Exception as exc:
                logger.warning(
                    "Optional NLP HTTP provider error",
                    extra={"error_type": type(exc).__name__, "attempt": attempt + 1},
                )
                last_error = "provider_network_error"

        return NLPProviderResult(
            provider_name=self._config.provider_name,
            model_version=self._config.model_version or self._config.model_id,
            status=NLPGenerationStatus.UNAVAILABLE,
            latency_ms=round((time.perf_counter() - start) * 1000.0, 2),
            detail=last_error,
        )

    def _parse_http_json(self, raw_payload: object, *, latency_ms: float) -> NLPProviderResult:
        if not isinstance(raw_payload, dict):
            return NLPProviderResult(
                provider_name=self._config.provider_name,
                model_version=self._config.model_id,
                status=NLPGenerationStatus.UNAVAILABLE,
                latency_ms=latency_ms,
                detail="malformed_provider_envelope",
            )
        choices = raw_payload.get("choices")
        if not isinstance(choices, list) or not choices:
            return NLPProviderResult(
                provider_name=self._config.provider_name,
                model_version=self._config.model_id,
                status=NLPGenerationStatus.UNAVAILABLE,
                latency_ms=latency_ms,
                detail="missing_provider_choices",
            )
        msg = choices[0].get("message") if isinstance(choices[0], dict) else None
        content = msg.get("content") if isinstance(msg, dict) else None
        if not isinstance(content, str) or not content.strip():
            return NLPProviderResult(
                provider_name=self._config.provider_name,
                model_version=self._config.model_id,
                status=NLPGenerationStatus.UNAVAILABLE,
                latency_ms=latency_ms,
                detail="empty_provider_message",
            )
        try:
            parsed = json.loads(content)
        except json.JSONDecodeError:
            return NLPProviderResult(
                provider_name=self._config.provider_name,
                model_version=self._config.model_id,
                status=NLPGenerationStatus.UNAVAILABLE,
                latency_ms=latency_ms,
                detail="malformed_provider_json",
            )
        if not isinstance(parsed, dict):
            return NLPProviderResult(
                provider_name=self._config.provider_name,
                model_version=self._config.model_id,
                status=NLPGenerationStatus.UNAVAILABLE,
                latency_ms=latency_ms,
                detail="non_object_provider_json",
            )
        allowed_keys = {"translated_text", "supported_concept_ids", "abstain"}
        if not set(parsed.keys()).issubset(allowed_keys):
            return NLPProviderResult(
                provider_name=self._config.provider_name,
                model_version=self._config.model_id,
                status=NLPGenerationStatus.UNAVAILABLE,
                latency_ms=latency_ms,
                detail="unexpected_provider_fields",
            )
        if parsed.get("abstain") is True:
            return NLPProviderResult(
                provider_name=self._config.provider_name,
                model_version=self._config.model_id,
                status=NLPGenerationStatus.ABSTAINED,
                latency_ms=latency_ms,
                detail="provider_abstained",
            )
        text = parsed.get("translated_text")
        concept_ids = parsed.get("supported_concept_ids")
        if not isinstance(text, str) or not text.strip():
            return NLPProviderResult(
                provider_name=self._config.provider_name,
                model_version=self._config.model_id,
                status=NLPGenerationStatus.UNAVAILABLE,
                latency_ms=latency_ms,
                detail="missing_translated_text",
            )
        if not isinstance(concept_ids, list) or not all(isinstance(c, str) for c in concept_ids):
            return NLPProviderResult(
                provider_name=self._config.provider_name,
                model_version=self._config.model_id,
                status=NLPGenerationStatus.UNAVAILABLE,
                latency_ms=latency_ms,
                detail="invalid_supported_concept_ids",
            )
        if _PROMPT_INJECTION_RE.search(text):
            return NLPProviderResult(
                provider_name=self._config.provider_name,
                model_version=self._config.model_id,
                status=NLPGenerationStatus.UNAVAILABLE,
                latency_ms=latency_ms,
                detail="prompt_injection_pattern_rejected",
            )
        return NLPProviderResult(
            provider_name=self._config.provider_name,
            model_version=self._config.model_version or self._config.model_id,
            status=NLPGenerationStatus.TRANSLATED,
            generated_text=text.strip(),
            supported_concept_ids=concept_ids,
            confidence=None,
            latency_ms=latency_ms,
            detail="openai_compatible_json_parsed",
        )


def build_nlp_provider_from_env(env_cfg: NLPProviderEnvConfig | None = None) -> NLPProvider:
    """Build configured optional provider if explicitly enabled; otherwise fail-safe unconfigured."""
    cfg = env_cfg or NLPProviderEnvConfig()
    if not cfg.nlp_external_provider_enabled or cfg.nlp_provider in ("", "not_configured", "none"):
        return NotConfiguredNLPProvider()
    provider_cfg = NLPProviderConfig(
        provider_name=cfg.nlp_provider,
        model_id=cfg.nlp_model,
        model_version=cfg.nlp_model,
        base_url=cfg.nlp_base_url,
        external_provider_enabled=cfg.nlp_external_provider_enabled,
        timeout_seconds=cfg.nlp_request_timeout,
        max_output_tokens=cfg.nlp_max_output_tokens,
    )
    return OpenAICompatibleNLPProvider(config=provider_cfg, api_key=cfg.nlp_api_key)
