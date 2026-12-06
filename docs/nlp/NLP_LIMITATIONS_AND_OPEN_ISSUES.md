# SIGNOVA — NLP Limitations, Blockers & Open Issues

| ID | Component / Issue | Status Tag | Exact Impact & Required Resolution |
|---|---|---|---|
| `BLK-01` | Verified ESL Lexicon & Concept Registry | `BLOCKED_BY_DATA` | Registry defaults to empty (`0 VERIFIED` real ESL production entries). Real `ESL <-> ar-EG` translation returns `UNSUPPORTED` / `NOT_CONFIGURED` until expert-verified ESL lexicon data is ingested under Gate 1–8 protocol. |
| `BLK-02` | Verified ESL Avatar Sign Assets | `BLOCKED_BY_DATA` | `AvatarPayload.playable` remains strictly `False` for real phrases until Deaf-validated `sign_asset_id` assets exist and connect to an external 3D Avatar renderer (`CONTRACT_ONLY`). |
| `BLK-03` | Independent `SemanticGroundingVerifier` (NLI) | `BLOCKED_BY_PROVIDER` | Runtime defaults to `UnconfiguredGroundingVerifier` (fails closed). Confirmed `Sign-to-Text` responses require deploying a validated multilingual/Arabic NLI grounding verifier alongside test fixtures. |
| `BLK-04` | External Generative / LLM Provider | `BLOCKED_BY_PROVIDER` | `NLP_EXTERNAL_PROVIDER_ENABLED` defaults to `False` with zero embedded credentials. External LLM realization requires authorized deployment credentials, privacy/PDPL clearance, and a grounding verifier. |
| `BLK-05` | Full Arabic Morphological Disambiguation | `PARTIALLY IMPLEMENTED` | `SafeFallbackMorphologicalAnalyzer` executes cleanly when `camel_tools` is unavailable, marking `degraded=True` (`full_arabic_morphological_disambiguation` unavailable). |
| `BLK-06` | External Subsystems (`CV`, `ASR`, `TTS`, `3D Avatar`) | `CONTRACT_ONLY` | Owned by separate teams; NLP enforces stable schemas (`CanonicalCVPredictionInput`, `AvatarPayload`, `TTSHandoffPayload`) and does not synthesize speech or video/animation frames. |
| `BLK-07` | Native `ar-EG` & Deaf `ESL` Human Evaluation | `REQUIRES_HUMAN_VALIDATION` | `BenchmarkSummary` & `NLPEvaluationReport` block production approval until real dataset evaluation and canonical dual-reviewer human sign-offs complete. |
