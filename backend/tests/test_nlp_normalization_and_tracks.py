"""Unit tests for TextNormalizer, TrackManager, GlossProcessor, and ArabicEnglishLanguageAnalyzer."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from backend.app.errors import LanguageBoundaryError
from backend.app.nlp.arabic_intelligence import ArabicEnglishLanguageAnalyzer
from backend.app.nlp.evidence import (
    EvidenceProvenance,
    GlossEvidenceEntry,
    InMemoryEvidenceRegistry,
    LanguageMeaning,
    SemanticConcept,
    VerificationState,
)
from backend.app.nlp.gloss_processing import GlossProcessor, NonManualSignalMetadata
from backend.app.nlp.normalization import GlossNormalizer
from backend.app.nlp.text_normalization import TextNormalizer
from backend.app.nlp.tracks import SpokenOutputStyle, TrackManager, TrackTier
from backend.app.schemas.common import SignLanguage, SpokenLanguage, TranslationDirection
from backend.app.schemas.cv import (
    CalibrationStatus,
    CVPredictionEvent,
    GlossCandidate,
    GlossPrediction,
    PredictionStatus,
)


def _verified_entry(
    *,
    gloss: str,
    sign_language: SignLanguage,
    spoken_language: SpokenLanguage,
    meaning: str,
    concept_id: str,
    is_research_only: bool = False,
) -> GlossEvidenceEntry:
    return GlossEvidenceEntry(
        gloss_id=f"gid_{concept_id}",
        normalized_gloss=gloss,
        sign_language=sign_language,
        is_research_only=is_research_only,
        concept=SemanticConcept(concept_id=concept_id, canonical_name=concept_id),
        meanings=[LanguageMeaning(spoken_language=spoken_language, meaning_text=meaning)],
        provenance=EvidenceProvenance(
            source_dataset="test_esl_bundle"
            if sign_language != SignLanguage.ARSL
            else "arsl_research_bundle",
            dataset_version="1.0.0",
            lexicon_version="1.0.0",
            license_id="TEST-ONLY",
            dialect="egypt" if sign_language == SignLanguage.ESL else "standard",
            source_type="test_fixture",
            verified_by="test_esl_expert",
            verified_at=datetime(2026, 12, 1, tzinfo=UTC),
        ),
        verification_state=VerificationState.VERIFIED,
        evidence_confidence=0.95,
    )


def test_text_normalization_preserves_distinctions_and_is_idempotent() -> None:
    normalizer = TextNormalizer()

    # Preserves أ/إ/آ vs ا, ى vs ي, ة vs ه, mixed scripts, numbers, dates, names
    raw = "  د.\u200f أحمد   عايز 2026-12-06  مُستَشفَى  SIGNOVA  في   مدينة   \u201cالقاهرة\u201d ! "
    res = normalizer.normalize(raw, language_hint=SpokenLanguage.AR_EG)
    assert res.original_text == raw
    assert "أحمد" in res.display_normalized_text
    assert "مُستَشفَى" in res.display_normalized_text
    assert "مستشفى" in res.search_normalized_text
    assert "2026-12-06" in res.display_normalized_text
    assert "SIGNOVA" in res.display_normalized_text
    assert "signova" in res.search_normalized_text
    assert res.contains_mixed_scripts is True

    # Meaningful Arabic distinctions must NOT be collapsed
    a1 = normalizer.normalize("أكل")
    a2 = normalizer.normalize("اكل")
    assert a1.search_normalized_text != a2.search_normalized_text

    m1 = normalizer.normalize("على")
    m2 = normalizer.normalize("علي")
    assert m1.search_normalized_text != m2.search_normalized_text

    t1 = normalizer.normalize("مدرسة")
    t2 = normalizer.normalize("مدرسه")
    assert t1.search_normalized_text != t2.search_normalized_text

    # Idempotence on display_normalized_text
    second = normalizer.normalize(res.display_normalized_text)
    assert second.display_normalized_text == res.display_normalized_text


def test_text_normalization_empty_punctuation_unicode_surrogate_and_digits() -> None:
    normalizer = TextNormalizer()

    empty_res = normalizer.normalize("   \u200b  \x07 ")
    assert empty_res.is_empty is True
    assert empty_res.display_normalized_text == ""
    assert empty_res.tokens == []

    # Lone surrogate replaced safely without crashing
    surrogate_res = normalizer.normalize("سلام \ud800 مصر")
    assert "\ufffd" in surrogate_res.display_normalized_text

    # Eastern Arabic digits preserved in display view, indexed cleanly in digit view
    num_res = normalizer.normalize("الساعة ١٠ يوم ١٥/١٢/٢٠٢٦")
    assert "١٠" in num_res.display_normalized_text
    assert "10" in num_res.digit_normalized_search_text
    assert "15/12/2026" in num_res.digit_normalized_search_text


def test_track_manager_isolation_directions_and_non_silent_detection() -> None:
    tm = TrackManager(allow_arsl_research=False)

    p_esl = tm.validate_route(
        sign_language=SignLanguage.ESL,
        spoken_language=SpokenLanguage.AR_EG,
        direction=TranslationDirection.SIGN_TO_SPEECH,
    )
    assert p_esl.tier == TrackTier.PRIMARY_PRODUCTION

    p_asl = tm.validate_route(
        sign_language=SignLanguage.ASL,
        spoken_language=SpokenLanguage.EN,
        direction=TranslationDirection.SPEECH_TO_SIGN,
    )
    assert p_asl.tier == TrackTier.SECONDARY_PRODUCTION

    # ESL -> ar-MSA style keeps underlying ESL track unchanged
    effective_msa = tm.resolve_effective_target_language(
        sign_language=SignLanguage.ESL,
        base_spoken_language=SpokenLanguage.AR_EG,
        target_style=SpokenOutputStyle.MODERN_STANDARD_ARABIC,
    )
    assert effective_msa == SpokenLanguage.AR_MSA

    # Invalid pair ESL -> en rejected
    with pytest.raises(LanguageBoundaryError):
        tm.validate_route(
            sign_language=SignLanguage.ESL,
            spoken_language=SpokenLanguage.EN,
            direction=TranslationDirection.SIGN_TO_SPEECH,
        )

    # ArSL without research flag rejected; ArSL even with research flag blocked when disabled
    with pytest.raises(LanguageBoundaryError):
        tm.validate_route(
            sign_language=SignLanguage.ARSL,
            spoken_language=SpokenLanguage.AR_MSA,
            direction=TranslationDirection.SIGN_TO_SPEECH,
            is_research_only=False,
        )
    with pytest.raises(LanguageBoundaryError):
        tm.validate_route(
            sign_language=SignLanguage.ARSL,
            spoken_language=SpokenLanguage.AR_MSA,
            direction=TranslationDirection.SIGN_TO_SPEECH,
            is_research_only=True,
        )

    # Heuristic language detection never returns is_guaranteed=True
    det = tm.detect_spoken_language("إزيك عايز مساعدة")
    assert det.detected_language == SpokenLanguage.AR_EG
    assert det.is_guaranteed is False


def test_evidence_registry_rejects_cross_track_and_non_verified_ingestion() -> None:
    reg = InMemoryEvidenceRegistry(allow_test_fixtures=True)
    esl_entry = _verified_entry(
        gloss="مستشفى",
        sign_language=SignLanguage.ESL,
        spoken_language=SpokenLanguage.AR_EG,
        meaning="مستشفى",
        concept_id="C_HOSP",
    )
    reg.ingest_verified_entry(esl_entry)

    # Unverified entry cannot enter ingest_verified_entry
    unverified = esl_entry.model_copy(
        update={
            "gloss_id": "gid_cand",
            "normalized_gloss": "طبيب",
            "concept": SemanticConcept(concept_id="C_DOC", canonical_name="doctor"),
            "verification_state": VerificationState.CANDIDATE,
        }
    )
    with pytest.raises(ValueError, match="Only VERIFIED entries"):
        reg.ingest_verified_entry(unverified)

    # ESL lexicon lookup must never return ArSL entries
    arsl_entry = _verified_entry(
        gloss="بيت",
        sign_language=SignLanguage.ARSL,
        spoken_language=SpokenLanguage.AR_MSA,
        meaning="بيت",
        concept_id="C_HOME_ARSL",
        is_research_only=True,
    )
    reg.register(arsl_entry)

    norm_toks = (
        GlossNormalizer()
        .normalize_sequence(
            [GlossPrediction(gloss="بيت", confidence=0.95)],
            sign_language=SignLanguage.ESL,
        )
        .tokens
    )
    esl_res = reg.resolve(
        norm_toks,
        sign_language=SignLanguage.ESL,
        target_spoken_language=SpokenLanguage.AR_EG,
    )
    assert esl_res.has_verified_evidence_for_all is False
    assert esl_res.unresolved_glosses == ["بيت"]


def test_gloss_processor_preserves_repetitions_alternatives_timing_and_unknowns() -> None:
    reg = InMemoryEvidenceRegistry(allow_test_fixtures=True)
    reg.register(
        _verified_entry(
            gloss="كتاب",
            sign_language=SignLanguage.ESL,
            spoken_language=SpokenLanguage.AR_EG,
            meaning="كتاب",
            concept_id="C_BOOK",
        )
    )

    gp = GlossProcessor(confidence_threshold=0.70)
    event = CVPredictionEvent(
        request_id="req_gp_1",
        session_id="sess_1",
        timestamp_ms=1000,
        sign_language=SignLanguage.ESL,
        status=PredictionStatus.ACCEPTED,
        confidence=0.88,
        model_id="esl-cv",
        model_version="0.1",
        calibration_status=CalibrationStatus.CALIBRATED,
        vocabulary_version="v1",
        preprocessing_version="p1",
        glosses=[
            GlossPrediction(
                gloss="كتاب",
                confidence=0.92,
                start_ms=0,
                end_ms=400,
                top_k=[GlossCandidate(gloss="قلم", confidence=0.05)],
            ),
            GlossPrediction(gloss="كتاب", confidence=0.88, start_ms=450, end_ms=850),
            GlossPrediction(gloss="كلمة_غريبة", confidence=0.55, start_ms=800, end_ms=1100),
        ],
    )
    processed = gp.process_event(
        event,
        expected_sign_language=SignLanguage.ESL,
        evidence_registry=reg,
        target_spoken_language=SpokenLanguage.AR_EG,
        non_manual_metadata=NonManualSignalMetadata(question_cue=True, eyebrows="raised"),
    )
    # Consecutive repetition MUST NOT be deleted
    assert len(processed.units) == 3
    assert processed.repetition_run_count == 1
    assert processed.units[1].is_repeated_occurrence is True
    assert processed.units[1].repetition_count == 2
    assert processed.units[0].alternative_lookup_keys == ["قلم"]
    assert processed.unknown_tokens == ["كلمة_غريبة"]
    assert processed.low_confidence_tokens == ["كلمة_غريبة"]
    assert "overlapping_gloss_timestamps" in processed.sequence_integrity_warnings
    assert processed.units[0].non_manual_metadata is not None
    assert processed.units[0].non_manual_metadata.question_cue is True


def test_arabic_language_intelligence_detects_negation_questions_dates_and_fallback() -> None:
    analyzer = ArabicEnglishLanguageAnalyzer()
    res = analyzer.analyze(
        "د. طارق مش عايز يروح المستشفى بكرة 2026-12-07؟", language_hint=SpokenLanguage.AR_EG
    )
    assert res.negated is True
    assert res.is_question is True
    assert "2026-12-07" in res.time_references
    assert "بكرة" in res.time_references
    assert any(e.text == "طارق" for e in res.named_entities)
    assert "عايز" in res.detected_dialect_markers
    assert res.morphology.degraded is True
    assert "full_arabic_morphological_disambiguation" in res.morphology.degraded_capabilities
