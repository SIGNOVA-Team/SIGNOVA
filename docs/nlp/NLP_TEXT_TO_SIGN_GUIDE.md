# SIGNOVA — Text-to-Sign Translation Guide

**Status:** `IMPLEMENTED` (`backend/app/nlp/text_to_sign.py`) | `BLOCKED_BY_DATA` *(Awaiting verified ESL sign assets)*

---

## 1. Endpoint

`POST /api/v1/nlp/text-to-sign` (`TextToSignRequest` -> `TextToSignResponse`)

## 2. Processing & Track-Specific Sign Grammar

Text-to-Sign **does not** copy spoken Arabic or English word order into sign gloss sequences:
1. Normalize input (`TextNormalizer`) keeping display and search forms intact.
2. Analyze sentences via `ArabicEnglishLanguageAnalyzer` extracting negation, question type, time expressions, dates, quantities, dialect markers, and named entities.
3. Resolve meaningful tokens against **`VERIFIED` entries only** (`InMemoryEvidenceRegistry.lookup_for_text_to_sign`).
4. Apply `SignGrammarOrderer` (`ESL_TOPIC_COMMENT_WH_NEG_FINAL` / `ASL_TOPIC_COMMENT_WH_FINAL`): places temporal references first (`Time -> Topic/Comment`), moves `wh_question` / `negation_marker` signs to clause-final position, and attaches `NonManualInstruction` cues (`negation_headshake`, `question_brow_cue`).
5. Validate sign assets in `AvatarPayload`:
   - Verified concept + verified `sign_asset_id` across all tokens $\rightarrow$ `SUCCESS`, `playable=True`.
   - Missing concepts or missing `sign_asset_id` $\rightarrow$ `PARTIAL` or `UNSUPPORTED`, `playable=False` (never fabricates fake animations or joint arrays).
