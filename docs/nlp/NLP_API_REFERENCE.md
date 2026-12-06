# SIGNOVA — Versioned NLP API Reference (`/api/v1`)

**Router Modules:** [nlp.py](../../backend/app/api/routes/nlp.py), [translation.py](../../backend/app/api/routes/translation.py), [sessions.py](../../backend/app/api/routes/sessions.py), [health.py](../../backend/app/api/routes/health.py)

---

## 1. Endpoints Summary

| Method & Path | Purpose | Status Tag |
|---|---|---|
| `POST /api/v1/nlp/sign-to-text` | Comprehensive Sign-to-Text (`SemanticRepresentation`, `ProcessedGlossSequence`, `TTSHandoffPayload`, separated confidence) | `IMPLEMENTED` |
| `POST /api/v1/nlp/text-to-sign` | Arabic/English Text-to-Sign (`LinguisticAnalysisResult`, `SignGrammarOrderer`, `AvatarPayload`) | `IMPLEMENTED` (`BLOCKED_BY_DATA`) |
| `POST /api/v1/nlp/normalize` | Deterministic 3-form normalization (`original`, `display`, `search`) + optional uncertain language hint | `IMPLEMENTED` |
| `POST /api/v1/nlp/analyze` | Sentences, negation, questions, dates, quantities, entities, Egyptian markers, morphology status | `IMPLEMENTED` (`PARTIALLY IMPLEMENTED`) |
| `GET /api/v1/nlp/capabilities` | Honest subsystem readiness, per-track verified lexicon status, provider & grounding status (`production_approved=False`) | `IMPLEMENTED` |
| `POST /api/v1/translate/sign-to-text` | Existing backward-compatible translation boundary endpoint | `IMPLEMENTED` |
| `DELETE /api/v1/sessions/{session_id}/context` | Clear bounded conversation history without deleting session | `IMPLEMENTED` |

---

## 2. Example JSON Payloads (Verified Against Tests)

### `POST /api/v1/nlp/normalize`
```json
{
  "request_id": "norm_1",
  "text": "  د. أحمد  عايز  2026  ",
  "language_hint": "ar-EG",
  "include_language_detection": true
}
```

### `POST /api/v1/nlp/sign-to-text` (No verified ESL lexicon -> Safe `UNSUPPORTED` abstention)
```json
{
  "request_id": "s2t_api_1",
  "cv_input": {
    "request_id": "s2t_api_1",
    "session_id": "ephem_1",
    "sequence_id": "seq_1",
    "sign_language": "ESL",
    "glosses": [{"gloss": "مستشفى", "confidence": 0.9}],
    "confidence": 0.9,
    "status": "accepted",
    "calibration_status": "calibrated",
    "model_id": "esl-cv",
    "model_version": "0.1"
  }
}
```

### `POST /api/v1/nlp/text-to-sign`
```json
{
  "request_id": "t2s_api_1",
  "source_text": "السلام عليكم",
  "sign_language": "ESL",
  "spoken_language": "ar-EG"
}
```
Response sets `"status": "UNSUPPORTED"` and `"avatar_payload": {"playable": false, ...}` cleanly when verified assets are missing.
