# SIGNOVA — Language & Track Policy (`ADR-001` Enforced)

**Status:** `IMPLEMENTED` (`backend/app/nlp/tracks.py`, `backend/app/schemas/common.py`)

---

## 1. Official Language Tracks

| Track | Sign Language | Spoken / Written Language | Tier (`TrackTier`) | Default Operational Policy |
|---|---|---|---|---|
| **Primary Track** | `ESL` (Egyptian Sign Language) | `ar-EG` (Egyptian Arabic default; explicit `ar-MSA` output style configurable without changing ESL track) | `primary_production` | Active pipeline enabled; awaiting `VERIFIED` ESL lexicon entries (`BLOCKED_BY_DATA`). |
| **Secondary Track** | `ASL` (American Sign Language) | `en` (English) | `secondary_production` | Active pipeline enabled; rejects Arabic script glosses and Arabic target styles. |
| **Research Track** | `ArSL` (Arabic Sign Language) | `ar-MSA` (Modern Standard Arabic) | `research_only` | **Disabled on production routes** (`allow_arsl_research=False` default); must always carry `is_research_only=True`. |

## 2. Hardening Rules

1. **Strict Non-Substitution:** `ArSL` datasets (`ArabSign`, `KArSL-502`, `Isharah-500`) cannot be loaded into `ESL` registries or normalized as `ESL` (`FORBIDDEN_ESL_DATASET_MARKERS`).
2. **Direction Validation:** Invalid pairs (`ESL -> en`, `ASL -> ar-EG`, `ArSL -> is_research_only=False`) raise HTTP `400 LANGUAGE_BOUNDARY_VIOLATION` or `422` schema errors.
3. **Explicit Track Over Heuristic Detection:** `TrackManager.detect_spoken_language()` always returns `is_guaranteed=False` alongside `detection_method` and `uncertainty_reasons` (noting Arabic script ambiguity between `ar-EG` and `ar-MSA`). Automatic detection **never** silently overrides caller-declared language tracks.
