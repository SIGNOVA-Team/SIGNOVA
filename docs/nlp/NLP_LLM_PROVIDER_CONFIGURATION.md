# SIGNOVA — Optional LLM Provider Configuration

**Status:** `IMPLEMENTED` (`backend/app/nlp/provider.py`) | `BLOCKED_BY_PROVIDER` *(Disabled by default; no secrets shipped)*

---

## 1. Environment Variables (`NLPProviderEnvConfig`)

| Variable | Default | Purpose |
|---|---|---|
| `NLP_PROVIDER` | `not_configured` | Provider identifier (e.g., `openai_compatible`) |
| `NLP_MODEL` | `None` | Model identifier string |
| `NLP_BASE_URL` | `None` | Base URL for OpenAI-compatible `/chat/completions` endpoint |
| `NLP_API_KEY` | `None` (`SecretStr`) | API secret (never logged or returned in HTTP responses) |
| `NLP_REQUEST_TIMEOUT` | `5.0` | HTTP request timeout in seconds (`0.0 < t <= 60.0`) |
| `NLP_MAX_OUTPUT_TOKENS` | `256` | Response token ceiling (`16..4096`) |
| `NLP_EXTERNAL_PROVIDER_ENABLED` | `False` | Explicit opt-in flag; zero external network traffic when `False` |

## 2. Security & Grounding Policy

- **No Video/Audio/Keypoints Sent:** `_sanitize_provider_messages()` sends **only** verified lexical concepts, normalized gloss text, and sanitized confirmed context strings.
- **No Self-Certification:** LLM responses require strict JSON schema parsing (`translated_text`, `supported_concept_ids`, optional `abstain`), structural validation (`TranslationOutputValidator`), and independent `SemanticGroundingVerifier` sign-off.
- **Fail-Safe Behavior:** Unconfigured, disabled, timeout, HTTP error, malformed JSON, unexpected keys, prompt-injection patterns, or ungrounded concepts map safely to `NOT_CONFIGURED`, `PROVIDER_ERROR`, or `UNCERTAIN` without crashing.
