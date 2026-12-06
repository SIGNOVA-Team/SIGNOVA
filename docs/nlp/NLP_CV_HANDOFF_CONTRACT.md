# SIGNOVA — CV-to-NLP Integration & Handoff Contract

**Status:** `IMPLEMENTED` (`backend/app/nlp/cv_adapter.py`, `backend/app/cv_boundary/validator.py`)

---

## 1. Boundary Ownership Rule

The Computer Vision team owns `ml/`, `isharah500/`, `karsl/`, `wlasl/`, tracking pipelines, and checkpoints. **Zero CV files were modified.** NLP consumes linguistic recognition outputs (`CanonicalCVPredictionInput` / `CVPredictionEvent`) — **never raw tensors**.

## 2. Canonical Contract (`CanonicalCVPredictionInput` `v1.0.0`)

Required fields: `request_id`, `session_id`, `sequence_id`, `sign_language`, `glosses` (`gloss`, `confidence`, `start_ms`, `end_ms`, `top_k`), sequence `confidence`, `status` (`accepted`/`uncertain`/`rejected`), `calibration_status` (`calibrated`/`uncalibrated`/`unknown`), `model_id`, `model_version`, optional `non_manual_metadata`, and provenance fields.

## 3. Legacy Tensor Rejection & KArSL Isolation

- **Raw Tensors Rejected:** `reject_raw_tensor_payload()` raises `422 CV_PAYLOAD_INVALID` if `(T, 126)`, `(T, 2, 63)`, `(32, 150)` keypoint/feature keys (`keypoints`, `features`, `landmarks`, `raw_tensor`, `pose_bytes`) are sent directly into NLP generation.
- **KArSL Rule (`REQUIRES_HUMAN_VALIDATION` / Research Only):** `adapt_karsl_research_candidate()` converts `karsl/ml/integration/research_preview.py` outputs strictly into `KArSLResearchCandidateAdapterResult(status="research_candidate", confirmed=False, sign_language=SignLanguage.ARSL, is_research_only=True, esl_eligible=False)`. Candidate KArSL labels can **never** enter production ESL translation.
