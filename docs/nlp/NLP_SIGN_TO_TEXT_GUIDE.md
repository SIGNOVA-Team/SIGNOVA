# SIGNOVA — Sign-to-Text Translation Guide

**Status:** `IMPLEMENTED` (`SignToTextNLPEngine` & `SignToTextTranslationService`) | `BLOCKED_BY_DATA` *(No real ESL lexicon)*

---

## 1. Endpoints

- **Backward-Compatible Boundary Route:** `POST /api/v1/translate/sign-to-text` (`TranslationRequest` -> `TranslationResponse`)
- **Full NLP v1 Route:** `POST /api/v1/nlp/sign-to-text` (`SignToTextNLPRequest` -> `SignToTextNLPResponse`)

## 2. Processing Stages

1. Validate explicit route (`ESL <-> ar-EG` or explicit `target_style="ar-MSA"` without mutating ESL track).
2. Gate CV inputs via `CVBoundaryService` (`REJECTED` -> `INVALID_INPUT`; `UNCALIBRATED` / low confidence -> `UNCERTAIN`).
3. Process ordered gloss sequence with `GlossProcessor` (preserving repeated tokens, `top_k` candidates, timestamps, and `NonManualSignalMetadata`).
4. Resolve glosses against verified entries in `InMemoryEvidenceRegistry`.
5. Build `SemanticRepresentation` recording verified concepts, unsupported tokens, negation, and question cues.
6. Handle zero/partial coverage honestly:
   - `0` verified tokens $\rightarrow$ `UNSUPPORTED` (`translated_text=None`, `confirmed=False`).
   - Mixed verified + unverified tokens $\rightarrow$ `PARTIAL` (`confirmed=False`, unsupported concepts listed, `tts_handoff.speakable=False`).
7. When `100%` of tokens have verified evidence, invoke configured `NLPProvider` (or deterministic grounded synthesis if tested with an active `SemanticGroundingVerifier`).
8. Validate output structure (`TranslationOutputValidator`) AND independent semantic grounding (`SemanticGroundingVerifier` — fails closed when `UnconfiguredGroundingVerifier` is active).
9. Return validated response with `SeparatedConfidenceReport` and `TTSHandoffPayload`.
