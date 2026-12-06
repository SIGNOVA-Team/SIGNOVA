# SIGNOVA — NLP Evaluation Framework

**Module:** [evaluation.py](../../backend/app/nlp/evaluation.py)  
**Status:** `IMPLEMENTED` *(Metrics & Hardened Threshold Gates)* | `REQUIRES_HUMAN_VALIDATION` *(No real ESL dataset evaluated)*

---

## 1. Implemented Metrics

- **Sign-to-Text Metrics:**
  - `exact_match_rate`, `sequence_token_f1`, `compute_wer`, `compute_chrf`, `compute_bleu`
  - `unsupported_reported_concept_rate`, `metadata_unsupported_concept_rate`, `actual_hallucination_rate` *(verified samples only)*, `abstention_rate`, `abstention_precision`, `abstention_recall`, `false_acceptance_rate`, `p50_latency_ms`, `p95_latency_ms` (`linear_r7`)
- **Text-to-Sign Metrics:**
  - `evaluate_text_to_sign_sample()` & `aggregate_text_to_sign_results()`: `sign_sequence_exact_match_rate`, `mean_gloss_error_rate` (`WER` on gloss sequences), `mean_concept_coverage`, `mean_verified_asset_coverage`, `mean_grammar_order_f1`, plus human expert hooks (`human_grammar_rating`, `human_expert_notes`).

## 2. Hardened Release Policy & Multi-Tier Reporting

- `EvaluationDatasetStatus.FIXTURE_ONLY` vs. `EvaluationDatasetStatus.VALIDATED_DATASET` strictly prevents computing production readiness metrics from synthetic test fixtures.
- Production claims require an independently approved `ReleaseThresholdPolicy` (distinct technical lead & domain expert approvers), auditable `HumanEvaluationSignOff` (`>= 2` canonical NFC-distinct `ar-EG` and `ESL` reviewers), `100%` unique `sample_id`s, and strict hallucination coverage consistency.
- `generate_nlp_evaluation_report()` emits `NLPEvaluationReport` explicitly keeping `production_readiness_approved = False` until real ESL dataset evaluation and human linguistic review pass.
