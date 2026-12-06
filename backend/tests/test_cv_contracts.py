"""Unit tests for CV Integration Boundary schemas, ADR-001 isolation, and uncertainty."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from backend.app.cv_boundary.validator import CVBoundaryService
from backend.app.errors import LanguageBoundaryError
from backend.app.schemas.common import (
    LanguagePair,
    SignLanguage,
    SpokenLanguage,
    TranslationDirection,
)
from backend.app.schemas.cv import (
    CVPredictionEvent,
    GlossPrediction,
    PredictionStatus,
)
from backend.app.schemas.translation import (
    TranslationProviderStatus,
    TranslationRequest,
    TranslationResponse,
)


def _valid_cv_payload(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "request_id": "req_test_001",
        "session_id": "sess_test_001",
        "timestamp_ms": 1765000000000,
        "window_start_ms": 1764999999000,
        "window_end_ms": 1765000000000,
        "sign_language": "ESL",
        "is_research_only": False,
        "status": "accepted",
        "confidence": 0.92,
        "model_id": "cv_esl_boundary_stub",
        "model_version": "0.1.0",
        "calibration_status": "calibrated",
        "calibration_version": "temp_v1",
        "vocabulary_version": "esl_vocab_stub_v1",
        "preprocessing_version": "pose_norm_v1",
        "glosses": [
            {
                "gloss": "SIGN_PLACEHOLDER_A",
                "confidence": 0.92,
                "start_ms": 1764999999100,
                "end_ms": 1764999999900,
                "top_k": [
                    {"gloss": "SIGN_PLACEHOLDER_A", "confidence": 0.92},
                    {"gloss": "SIGN_PLACEHOLDER_B", "confidence": 0.06},
                ],
            }
        ],
        "quality_flags": [],
        "rejection_reason": None,
    }
    payload.update(overrides)
    return payload


def test_valid_accepted_cv_payload_passes_boundary() -> None:
    event = CVPredictionEvent.model_validate(_valid_cv_payload())
    service = CVBoundaryService(acceptance_threshold=0.75)
    evaluation = service.evaluate(event, expected_sign_language=SignLanguage.ESL)

    assert evaluation.effective_status == PredictionStatus.ACCEPTED
    assert evaluation.confirmed is True
    assert evaluation.requires_confirmation is False
    assert evaluation.allow_nlp is True
    assert evaluation.allow_tts is True
    assert evaluation.normalized_glosses == ["SIGN_PLACEHOLDER_A"]
    assert evaluation.missing_gloss is False


def test_valid_rejected_cv_payload_preserves_rejection_and_blocks_nlp_tts() -> None:
    event = CVPredictionEvent.model_validate(
        _valid_cv_payload(
            status="rejected",
            confidence=0.0,
            glosses=[],
            quality_flags=["NO_HAND_DETECTED"],
            rejection_reason="no_hand",
        )
    )
    service = CVBoundaryService(acceptance_threshold=0.75)
    evaluation = service.evaluate(event, expected_sign_language=SignLanguage.ESL)

    assert evaluation.effective_status == PredictionStatus.REJECTED
    assert evaluation.confirmed is False
    assert evaluation.requires_confirmation is False
    assert evaluation.allow_nlp is False
    assert evaluation.allow_tts is False
    assert evaluation.normalized_glosses == []
    assert "NO_HAND_DETECTED" in evaluation.reasons
    assert "no_hand" in evaluation.reasons


@pytest.mark.parametrize("reported_status", ["accepted", "uncertain"])
@pytest.mark.parametrize("calibration_status", ["uncalibrated", "unknown"])
def test_uncalibrated_prediction_is_consistently_downgraded_to_uncertain(
    reported_status: str,
    calibration_status: str,
) -> None:
    event = CVPredictionEvent.model_validate(
        _valid_cv_payload(
            status=reported_status,
            calibration_status=calibration_status,
            calibration_version=None,
            confidence=0.98,
        )
    )
    service = CVBoundaryService(acceptance_threshold=0.50)
    evaluation = service.evaluate(event)

    assert evaluation.effective_status == PredictionStatus.UNCERTAIN
    assert evaluation.confirmed is False
    assert evaluation.requires_confirmation is True
    assert evaluation.allow_nlp is False
    assert evaluation.allow_tts is False
    assert "UNCALIBRATED_MODEL" in evaluation.reasons


def test_calibrated_low_confidence_prediction_remains_uncertain() -> None:
    event = CVPredictionEvent.model_validate(
        _valid_cv_payload(
            status="accepted",
            confidence=0.62,
            glosses=[{"gloss": "SIGN_PLACEHOLDER_A", "confidence": 0.62}],
        )
    )
    service = CVBoundaryService(acceptance_threshold=0.75)
    evaluation = service.evaluate(event)

    assert evaluation.effective_status == PredictionStatus.UNCERTAIN
    assert evaluation.confirmed is False
    assert evaluation.requires_confirmation is True
    assert evaluation.allow_nlp is False
    assert evaluation.allow_tts is False
    assert "LOW_CONFIDENCE" in evaluation.reasons


@pytest.mark.parametrize("bad_conf", [-0.1, 1.01, float("nan"), float("inf"), True, False])
def test_confidence_validation_rejects_out_of_range_nonfinite_or_bool(bad_conf: object) -> None:
    with pytest.raises(ValidationError):
        CVPredictionEvent.model_validate(_valid_cv_payload(confidence=bad_conf))

    with pytest.raises(ValidationError):
        GlossPrediction.model_validate({"gloss": "SIGN_PLACEHOLDER_A", "confidence": bad_conf})


@pytest.mark.parametrize("reported_status", ["accepted", "uncertain"])
def test_missing_and_invalid_gloss_handling(reported_status: str) -> None:
    # Blank gloss token is invalid at schema level.
    with pytest.raises(ValidationError, match="must not be empty"):
        GlossPrediction.model_validate({"gloss": "   ", "confidence": 0.9})

    # Missing glosses never become accepted and never reach NLP/TTS.
    event = CVPredictionEvent.model_validate(
        _valid_cv_payload(status=reported_status, confidence=0.90, glosses=[])
    )
    evaluation = CVBoundaryService(acceptance_threshold=0.75).evaluate(event)
    assert evaluation.effective_status == PredictionStatus.UNCERTAIN
    assert evaluation.confirmed is False
    assert evaluation.allow_nlp is False
    assert evaluation.allow_tts is False
    assert evaluation.missing_gloss is True
    assert evaluation.normalized_glosses == []
    assert "MISSING_GLOSS" in evaluation.reasons


def test_invalid_window_timestamps_and_extra_fields_rejected() -> None:
    with pytest.raises(ValidationError, match="window_end_ms"):
        CVPredictionEvent.model_validate(
            _valid_cv_payload(window_start_ms=2000, window_end_ms=1000)
        )

    with pytest.raises(ValidationError):
        CVPredictionEvent.model_validate(_valid_cv_payload(unexpected_field="boom"))


def test_esl_asl_arsl_linguistic_separation() -> None:
    # Primary ESL <-> ar-EG and secondary ASL <-> en are valid.
    esl_pair = LanguagePair(sign_language=SignLanguage.ESL, spoken_language=SpokenLanguage.AR_EG)
    asl_pair = LanguagePair(sign_language=SignLanguage.ASL, spoken_language=SpokenLanguage.EN)
    assert esl_pair.sign_language == SignLanguage.ESL
    assert asl_pair.sign_language == SignLanguage.ASL

    # Undocumented combinations must be rejected explicitly by LanguagePair policy.
    for bad_sign, bad_spoken, bad_research in (
        (SignLanguage.ESL, SpokenLanguage.EN, False),
        (SignLanguage.ESL, SpokenLanguage.AR_MSA, False),
        (SignLanguage.ASL, SpokenLanguage.AR_EG, False),
        (SignLanguage.ASL, SpokenLanguage.AR_MSA, False),
        (SignLanguage.ARSL, SpokenLanguage.AR_EG, True),
        (SignLanguage.ARSL, SpokenLanguage.EN, True),
        (SignLanguage.ESL, SpokenLanguage.AR_EG, True),
    ):
        with pytest.raises(ValidationError, match="Unsupported language pair"):
            LanguagePair(
                sign_language=bad_sign,
                spoken_language=bad_spoken,
                is_research_only=bad_research,
            )

    # ArSL without explicit research flag must fail.
    with pytest.raises(ValidationError, match="isolated research track"):
        LanguagePair(sign_language=SignLanguage.ARSL, spoken_language=SpokenLanguage.AR_MSA)

    # ArSL with is_research_only=True is valid for isolated research tagging.
    arsl_pair = LanguagePair(
        sign_language=SignLanguage.ARSL,
        spoken_language=SpokenLanguage.AR_MSA,
        is_research_only=True,
    )
    assert arsl_pair.is_research_only is True

    # ArSL CV payload without is_research_only=True must fail.
    with pytest.raises(ValidationError, match="is_research_only=True"):
        CVPredictionEvent.model_validate(
            _valid_cv_payload(sign_language="ArSL", is_research_only=False)
        )

    # Tagging an ArSL dataset (ArabSign, KArSL, Isharah-500) as ESL must fail.
    for dataset_name in ("ArabSign", "karsl-502", "Isharah-500"):
        with pytest.raises(ValidationError, match="cannot be tagged as ESL"):
            CVPredictionEvent.model_validate(
                _valid_cv_payload(sign_language="ESL", source_dataset=dataset_name)
            )

    # Cross-language session vs CV prediction mismatch must raise LanguageBoundaryError.
    asl_event = CVPredictionEvent.model_validate(_valid_cv_payload(sign_language="ASL"))
    with pytest.raises(LanguageBoundaryError, match="Sign language mismatch"):
        CVBoundaryService().evaluate(asl_event, expected_sign_language=SignLanguage.ESL)

    # Research-only ArSL is isolated from ESL and cannot dispatch to production NLP/TTS.
    arsl_event = CVPredictionEvent.model_validate(
        _valid_cv_payload(sign_language="ArSL", is_research_only=True)
    )
    with pytest.raises(LanguageBoundaryError, match="Sign language mismatch"):
        CVBoundaryService().evaluate(arsl_event, expected_sign_language=SignLanguage.ESL)
    arsl_eval = CVBoundaryService(allow_arsl_research=True).evaluate(arsl_event)
    assert arsl_eval.is_research_only is True
    assert arsl_eval.allow_nlp is False
    assert arsl_eval.allow_tts is False


def test_translation_request_and_response_honesty_contracts() -> None:
    cv_event = CVPredictionEvent.model_validate(_valid_cv_payload())
    req = TranslationRequest(
        request_id="req_t_1",
        session_id="sess_t_1",
        direction=TranslationDirection.SIGN_TO_SPEECH,
        language_pair=LanguagePair(),
        cv_prediction=cv_event,
    )
    assert req.direction == TranslationDirection.SIGN_TO_SPEECH

    # Explicit unconfigured state must not claim confirmed translation.
    resp = TranslationResponse(
        request_id="req_t_1",
        session_id="sess_t_1",
        direction=TranslationDirection.SIGN_TO_SPEECH,
        language_pair=LanguagePair(),
        status=TranslationProviderStatus.NOT_CONFIGURED,
        confirmed=False,
        detail="NLP provider not configured in Step 06.",
    )
    assert resp.status == TranslationProviderStatus.NOT_CONFIGURED

    with pytest.raises(ValidationError, match="must not contain translated_text"):
        TranslationResponse(
            request_id="req_t_1",
            session_id="sess_t_1",
            direction=TranslationDirection.SIGN_TO_SPEECH,
            language_pair=LanguagePair(),
            status=TranslationProviderStatus.NOT_CONFIGURED,
            confirmed=False,
            translated_text="fake text",
        )

    for forbidden_status in (
        TranslationProviderStatus.NOT_CONFIGURED,
        TranslationProviderStatus.UNAVAILABLE,
        TranslationProviderStatus.UNINTERPRETABLE,
    ):
        with pytest.raises(ValidationError):
            TranslationResponse(
                request_id="req_t_1",
                session_id="sess_t_1",
                direction=TranslationDirection.SIGN_TO_SPEECH,
                language_pair=LanguagePair(),
                status=forbidden_status,
                confirmed=False,
                translated_text="must not exist",
            )

    with pytest.raises(ValidationError, match="cannot set confirmed=True"):
        TranslationResponse(
            request_id="req_t_1",
            session_id="sess_t_1",
            direction=TranslationDirection.SIGN_TO_SPEECH,
            language_pair=LanguagePair(),
            status=TranslationProviderStatus.NEEDS_CONFIRMATION,
            confirmed=True,
        )

    with pytest.raises(ValidationError, match="confirmed=True"):
        TranslationResponse(
            request_id="req_t_1",
            session_id="sess_t_1",
            direction=TranslationDirection.SIGN_TO_SPEECH,
            language_pair=LanguagePair(),
            status=TranslationProviderStatus.TRANSLATED,
            confirmed=False,
            translated_text="مثال",
        )

    with pytest.raises(ValidationError, match="non-empty translated_text"):
        TranslationResponse(
            request_id="req_t_1",
            session_id="sess_t_1",
            direction=TranslationDirection.SIGN_TO_SPEECH,
            language_pair=LanguagePair(),
            status=TranslationProviderStatus.TRANSLATED,
            confirmed=True,
            translated_text="   ",
        )

    valid_translated = TranslationResponse(
        request_id="req_t_1",
        session_id="sess_t_1",
        direction=TranslationDirection.SIGN_TO_SPEECH,
        language_pair=LanguagePair(),
        status=TranslationProviderStatus.TRANSLATED,
        confirmed=True,
        translated_text="مثال مصري",
        missing_tokens=[],
        unsupported_concept_ids=[],
    )
    assert valid_translated.confirmed is True
