# SIGNOVA — NLP System Architecture

**Status:** `IMPLEMENTED` *(Code & Contracts)* | `BLOCKED_BY_DATA` *(No Production ESL Lexicon)* | `BLOCKED_BY_PROVIDER` *(External LLM Disabled by Default)*  
**Repository Scope:** `backend/app/nlp/*`, `backend/app/api/routes/nlp.py`, `backend/app/api/routes/translation.py`, `backend/app/schemas/*`

---

## 1. End-to-End Architecture

SIGNOVA isolates Natural Language Processing and Language Intelligence from Computer Vision model internals (`ml/`, `isharah500/`, `karsl/`, `wlasl/`), physical hardware, ASR engines, and TTS audio synthesis.

### A. Sign-to-Text Pipeline (`IMPLEMENTED`)
`CanonicalCVPredictionInput` / `CVPredictionEvent`
$\rightarrow$ `CVBoundaryService` *(calibration, confidence threshold `>= 0.70`, ADR-001 track guard)*
$\rightarrow$ `TrackManager` *(explicit route validation; ArSL research isolation)*
$\rightarrow$ `GlossProcessor` *(token cleaning, repetition preservation, `top_k` preservation, timestamp monotonicity, vocabulary check)*
$\rightarrow$ `InMemoryEvidenceRegistry` *(verified lexical lookup strictly within sign language)*
$\rightarrow$ `SemanticRepresentation` *(concepts, negation, question cues, NMS metadata, separated confidence)*
$\rightarrow$ `SessionContextManager` *(optional bounded same-session history)*
$\rightarrow$ `NLPProvider` *(unconfigured fail-safe default, deterministic verified-lexicon realizer with verifier, or optional `OpenAICompatibleNLPProvider`)*
$\rightarrow$ `TranslationOutputValidator` + `SemanticGroundingVerifier` *(mandatory fail-closed NLI gate)*
$\rightarrow$ `TTSHandoffPayload` *(validated speakable status)*

### B. Text-to-Sign Pipeline (`IMPLEMENTED`, `BLOCKED_BY_DATA` for real ESL assets)
Arabic / English Text
$\rightarrow$ `TrackManager` *(direction & pair validation; non-silent heuristic detector)*
$\rightarrow$ `TextNormalizer` *(`original_text`, `display_normalized_text`, `search_normalized_text`)*
$\rightarrow$ `ArabicEnglishLanguageAnalyzer` *(sentence splitting, negation, questions, dates, quantities, entities, dialect cues, optional morphology hook)*
$\rightarrow$ `SessionContextManager` *(optional bounded same-session reference hints)*
$\rightarrow$ `InMemoryEvidenceRegistry.lookup_for_text_to_sign` *(strictly `VERIFIED` entries)*
$\rightarrow$ `SignGrammarOrderer` *(track-specific Time $\rightarrow$ Topic/Entity $\rightarrow$ Comment $\rightarrow$ WH/Negation order)*
$\rightarrow$ `AvatarPayload` + `AvatarPayloadValidator` *(Three.js-independent IR; strictly `playable=False` unless every asset is verified)*

---

## 2. Capability Maturity Matrix

| Subsystem Component | Status Tag | Verification / Dependency Basis |
|---|---|---|
| Track & Pair Isolation (`tracks.py`) | `IMPLEMENTED` | Unit + API tested (`74/74` backend suite) |
| Arabic/English Normalization (`text_normalization.py`) | `IMPLEMENTED` | Deterministic & idempotent across `ar-EG`, `ar-MSA`, `en` |
| Gloss Processing (`gloss_processing.py`) | `IMPLEMENTED` | Preserves consecutive repetitions, timing, & NMS |
| Arabic Intelligence (`arabic_intelligence.py`) | `PARTIALLY IMPLEMENTED` | Rule-based + `SafeFallbackMorphologicalAnalyzer`; `camel_tools` optional/not installed (`degraded=True`) |
| Lexicon & Evidence Store (`evidence.py`) | `IMPLEMENTED` / `BLOCKED_BY_DATA` | Registry code implemented; `0 VERIFIED` real ESL production entries loaded |
| Sign-to-Text Engine (`sign_to_text.py`, `service.py`) | `IMPLEMENTED` / `BLOCKED_BY_DATA` | Fails closed (`NOT_CONFIGURED` / `UNSUPPORTED`) without verified ESL evidence & verifier |
| Text-to-Sign Engine (`text_to_sign.py`) | `IMPLEMENTED` / `BLOCKED_BY_DATA` | Pipeline implemented; blocked from playable production sign output by missing verified sign assets |
| External LLM Provider (`provider.py`) | `IMPLEMENTED` / `BLOCKED_BY_PROVIDER` | Disabled by default (`NLP_EXTERNAL_PROVIDER_ENABLED=False`); requires endpoint + key |
| CV / Avatar / TTS Contracts (`cv_adapter.py`, `avatar_tts.py`) | `CONTRACT_ONLY` / `IMPLEMENTED` | Adapters & schema validators implemented; downstream CV/Avatar/TTS engines owned externally |
| Human & Dataset Evaluation (`evaluation.py`) | `IMPLEMENTED` / `REQUIRES_HUMAN_VALIDATION` | Metrics & release gates implemented; real benchmark awaits verified ESL corpus & reviewers |
