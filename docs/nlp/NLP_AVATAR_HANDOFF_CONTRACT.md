# SIGNOVA — 3D Avatar Handoff Contract (`CONTRACT_ONLY` / IR Validator `IMPLEMENTED`)

**Module:** [avatar_tts.py](../../backend/app/nlp/avatar_tts.py) | [validator.py](../../backend/app/nlp/validator.py) (`AvatarPayloadValidator`)

---

## 1. Engine-Independent Intermediate Representation (`AvatarPayload v1.0.0`)

SIGNOVA NLP outputs **language-level sign instructions** (`AvatarPayload`), decoupled from Three.js, Unity, Blender, or any skeletal rendering runtime. NLP **never invents skeletal joint coordinates**.

### Core Fields
- `schema_version`: `"1.0.0"`
- `sequence_id`, `sign_language`, `grammar_template_applied`
- `sign_units`: ordered `AvatarSignUnit` items (`order_index`, `concept_id`, `gloss`, `sign_asset_id`, `is_verified_asset`, `duration_hint_ms`, `start_ms`, `end_ms`, `non_manual_instructions`, `source_tokens`)
- `missing_asset_concepts`, `unsupported_concepts`, `alternatives`, `sequence_confidence`, `limitations`
- `playable` (`bool`): Enforced **`False`** unless `len(sign_units) > 0`, `missing_asset_concepts == []`, `unsupported_concepts == []`, and every unit has `is_verified_asset == True` with a non-empty `sign_asset_id`.
- `validation_status`: `playable_verified`, `partial_missing_assets`, `unavailable_no_verified_signs`, or `invalid_unverified_signs`.
