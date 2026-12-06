# SIGNOVA — TTS Handoff Contract (`CONTRACT_ONLY` / Payload Emitter `IMPLEMENTED`)

**Module:** [avatar_tts.py](../../backend/app/nlp/avatar_tts.py) | [validator.py](../../backend/app/nlp/validator.py) (`TTSHandoffValidator`)

---

## 1. Boundary Scope

Physical audio synthesis and speaker playback belong to a separate TTS subsystem (`GET /api/v1/ready` reports `tts_provider: not_configured`). NLP emits only a validated `TTSHandoffPayload`.

## 2. Schema (`TTSHandoffPayload v1.0.0`)

- `schema_version`: `"1.0.0"`
- `final_text`: Grounded spoken string (`None` on abstention/failure)
- `locale`: `ar-EG`, `ar-MSA`, or `en`
- `voice_style_hint`: Optional register hint
- `sentence_segments`: Tokenized sentence boundaries for streaming synthesis
- `pronunciation_metadata`: Populated **only** when verified (`None` by default)
- `translation_status`: Explicit NLP result status (`SUCCESS`, `PARTIAL`, `UNSUPPORTED`, `NOT_CONFIGURED`, etc.)
- `speakable`: Enforced **`False`** whenever `final_text` is absent or the response is unconfirmed (`PARTIAL` / `UNCERTAIN` / `UNSUPPORTED` / `NOT_CONFIGURED`).
