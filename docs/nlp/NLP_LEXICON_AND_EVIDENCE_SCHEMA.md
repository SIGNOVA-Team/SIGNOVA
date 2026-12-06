# SIGNOVA — Lexicon & Evidence Schema

**Status:** `IMPLEMENTED` (`backend/app/nlp/evidence.py`) | `BLOCKED_BY_DATA` (`0` production ESL entries)

---

## 1. Entry Fields (`GlossEvidenceEntry` + `EvidenceProvenance`)

- **Core Identifiers:** `gloss_id`, `normalized_gloss`, `canonical_lemma`, `sign_language`, `is_research_only`, `version`.
- **Semantics & Meanings:** `concept` (`concept_id`, `canonical_name`, `domain`), `meanings` (`ar-EG`, `ar-MSA`, `en`), `definitions`, `grammatical_properties`, `regional_variation`, `synonyms`, `contextual_usage`, `example_sentence_refs`, `sign_asset_id`.
- **Provenance & Verification:** `source_dataset`, `dataset_version`, `lexicon_version`, `license_id`, `dialect`, `source_type` (`curated_lexicon`, `annotated_corpus`, `test_fixture`), `verified_by`, `verified_at`, `evidence_uri`, `license_restrictions`, `reviewer_notes`, `created_at`.

## 2. Explicit Verification States & Production Guardrails

- **States (`VerificationState`):** `VERIFIED`, `CANDIDATE`, `UNVERIFIED`, `REJECTED`, `DEPRECATED`.
- Only `VERIFIED` entries with non-`test_fixture` provenance (in non-test environments) can satisfy production `Sign-to-Text` or `Text-to-Sign` resolution.
- `InMemoryEvidenceRegistry.ingest_verified_entry()` rejects `UNVERIFIED`/`CANDIDATE`/`REJECTED`, missing `verified_by`/`verified_at`, conflicting `concept_id`s, mixed `lexicon_version` / `dataset_version` bundles, or `ArSL` markers tagged as `ESL`.
- Test data stays strictly isolated behind `allow_test_fixtures=True` (`source_type="test_fixture"`).
