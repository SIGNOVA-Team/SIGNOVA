# SIGNOVA — NLP Modules & Responsibilities

| Module | File Path | Primary Classes / Functions | Status |
|---|---|---|---|
| **Track Policy** | [tracks.py](../../backend/app/nlp/tracks.py) | `TrackManager`, `TrackRoutePolicy`, `SpokenOutputStyle`, `LanguageDetectionResult` | `IMPLEMENTED` |
| **Text Normalization** | [text_normalization.py](../../backend/app/nlp/text_normalization.py) | `TextNormalizer`, `NormalizedTextResult` | `IMPLEMENTED` |
| **Gloss Normalization** | [normalization.py](../../backend/app/nlp/normalization.py) | `GlossNormalizer`, `NormalizedGlossToken`, `normalize_gloss_text` | `IMPLEMENTED` |
| **Gloss Processing** | [gloss_processing.py](../../backend/app/nlp/gloss_processing.py) | `GlossProcessor`, `ProcessedGlossSequence`, `ProcessedGlossUnit`, `NonManualSignalMetadata` | `IMPLEMENTED` |
| **Semantic Layer** | [semantic.py](../../backend/app/nlp/semantic.py) | `SemanticRepresentation`, `SemanticConceptRef`, `ConfidenceBreakdown`, `build_semantic_from_verified_entries` | `IMPLEMENTED` |
| **Arabic Intelligence** | [arabic_intelligence.py](../../backend/app/nlp/arabic_intelligence.py) | `ArabicEnglishLanguageAnalyzer`, `MorphologicalAnalyzer`, `SafeFallbackMorphologicalAnalyzer` | `PARTIALLY IMPLEMENTED` |
| **Evidence & Lexicon** | [evidence.py](../../backend/app/nlp/evidence.py) | `InMemoryEvidenceRegistry`, `GlossEvidenceEntry`, `VerificationState`, `EvidenceProvenance` | `IMPLEMENTED` (`BLOCKED_BY_DATA`) |
| **Sign-to-Text Core** | [service.py](../../backend/app/nlp/service.py) | `SignToTextTranslationService` (preserves `/api/v1/translate/sign-to-text`) | `IMPLEMENTED` |
| **Sign-to-Text NLP v1** | [sign_to_text.py](../../backend/app/nlp/sign_to_text.py) | `SignToTextNLPEngine`, `SignToTextNLPRequest`, `SignToTextNLPResponse` | `IMPLEMENTED` |
| **Text-to-Sign Engine** | [text_to_sign.py](../../backend/app/nlp/text_to_sign.py) | `TextToSignTranslationEngine`, `SignGrammarOrderer`, `TextToSignRequest`, `TextToSignResponse` | `IMPLEMENTED` (`BLOCKED_BY_DATA`) |
| **Context Manager** | [context.py](../../backend/app/nlp/context.py) | `SessionContextManager`, `ContextResolutionResult` | `IMPLEMENTED` |
| **Provider Abstraction** | [provider.py](../../backend/app/nlp/provider.py) | `NLPProvider`, `NotConfiguredNLPProvider`, `OpenAICompatibleNLPProvider`, `NLPProviderEnvConfig` | `IMPLEMENTED` (`BLOCKED_BY_PROVIDER`) |
| **Validators & Grounding** | [validator.py](../../backend/app/nlp/validator.py) | `TranslationOutputValidator`, `SemanticGroundingVerifier`, `AvatarPayloadValidator`, `TTSHandoffValidator`, `NLPResultStatus` | `IMPLEMENTED` |
| **CV Integration Boundary** | [cv_adapter.py](../../backend/app/nlp/cv_adapter.py) | `CanonicalCVPredictionInput`, `adapt_karsl_research_candidate`, `reject_raw_tensor_payload` | `IMPLEMENTED` / `CONTRACT_ONLY` |
| **Avatar & TTS IR** | [avatar_tts.py](../../backend/app/nlp/avatar_tts.py) | `AvatarPayload`, `AvatarSignUnit`, `TTSHandoffPayload` | `CONTRACT_ONLY` |
| **Evaluation Framework** | [evaluation.py](../../backend/app/nlp/evaluation.py) | `aggregate_benchmark_results`, `compute_wer`, `compute_chrf`, `compute_bleu`, `evaluate_text_to_sign_sample`, `NLPEvaluationReport` | `IMPLEMENTED` (`REQUIRES_HUMAN_VALIDATION`) |
| **NLP FastAPI Routes** | [nlp.py](../../backend/app/api/routes/nlp.py) | `/api/v1/nlp/sign-to-text`, `/text-to-sign`, `/normalize`, `/analyze`, `/capabilities` | `IMPLEMENTED` |
