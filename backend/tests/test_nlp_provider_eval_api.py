"""Tests for OpenAI-compatible provider, Evaluation metrics, & /api/v1/nlp/* API endpoints."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from backend.app.config import BackendSettings
from backend.app.main import create_app
from backend.app.nlp.evaluation import (
    EvaluationDatasetStatus,
    TextToSignEvaluationSample,
    aggregate_text_to_sign_results,
    compute_bleu,
    compute_chrf,
    compute_wer,
    evaluate_text_to_sign_sample,
    generate_nlp_evaluation_report,
)
from backend.app.nlp.evidence import (
    EvidenceProvenance,
    GlossEvidenceEntry,
    InMemoryEvidenceRegistry,
    LanguageMeaning,
    SemanticConcept,
    VerificationState,
)
from backend.app.nlp.normalization import NormalizedGlossToken
from backend.app.nlp.provider import (
    NLPGenerationStatus,
    NLPProviderConfig,
    NLPProviderEnvConfig,
    NLPProviderRequest,
    OpenAICompatibleNLPProvider,
    build_nlp_provider_from_env,
)
from backend.app.schemas.common import LanguagePair, SignLanguage, SpokenLanguage
from backend.app.schemas.system import ComponentStatus


class _MockHTTPResponse:
    def __init__(self, status_code: int, payload: object) -> None:
        self.status_code = status_code
        self._payload = payload

    def json(self) -> object:
        return self._payload


class _MockHTTPClient:
    def __init__(self, exc: Exception | None = None, resp: _MockHTTPResponse | None = None) -> None:
        self._exc = exc
        self._resp = resp

    async def post(self, *args: object, **kwargs: object) -> _MockHTTPResponse:
        _ = (args, kwargs)
        if self._exc is not None:
            raise self._exc
        assert self._resp is not None
        return self._resp


def _sample_provider_request() -> NLPProviderRequest:
    entry = GlossEvidenceEntry(
        gloss_id="g1",
        normalized_gloss="شكرا",
        sign_language=SignLanguage.ESL,
        concept=SemanticConcept(concept_id="C_THANKS", canonical_name="thanks"),
        meanings=[LanguageMeaning(spoken_language=SpokenLanguage.AR_EG, meaning_text="شكراً")],
        provenance=EvidenceProvenance(
            source_dataset="test_esl",
            dataset_version="1.0",
            lexicon_version="1.0",
            license_id="TEST",
            dialect="cairo",
            source_type="test_fixture",
            verified_by="expert",
            verified_at=datetime(2026, 12, 1, tzinfo=UTC),
        ),
        verification_state=VerificationState.VERIFIED,
        evidence_confidence=0.9,
    )
    return NLPProviderRequest(
        request_id="r1",
        session_id="s1",
        language_pair=LanguagePair(
            sign_language=SignLanguage.ESL, spoken_language=SpokenLanguage.AR_EG
        ),
        normalized_glosses=[
            NormalizedGlossToken(
                index=0,
                original_gloss="شكرا",
                normalized_gloss="شكرا",
                lookup_key="شكرا",
                sign_language=SignLanguage.ESL,
                confidence=0.9,
            )
        ],
        semantic_evidence=[entry],
        target_register="ar-EG",
    )


@pytest.mark.anyio
async def test_openai_compatible_provider_security_and_failure_modes() -> None:
    # 1. Default env config never enables external transmission
    default_provider = build_nlp_provider_from_env(NLPProviderEnvConfig())
    assert (await default_provider.health()).status == ComponentStatus.NOT_CONFIGURED

    req = _sample_provider_request()

    # 2. Missing API key fails safely without crash
    no_key = OpenAICompatibleNLPProvider(
        config=NLPProviderConfig(
            provider_name="openai_compatible",
            model_id="test-model",
            base_url="https://example.invalid/v1",
            external_provider_enabled=True,
        ),
        api_key=None,
    )
    res_no_key = await no_key.generate(req)
    assert res_no_key.status == NLPGenerationStatus.NOT_CONFIGURED

    # 3. Valid structured JSON response
    ok_client = _MockHTTPClient(
        resp=_MockHTTPResponse(
            200,
            {
                "choices": [
                    {
                        "message": {
                            "content": '{"translated_text": "شكراً", "supported_concept_ids": ["C_THANKS"], "abstain": false}'
                        }
                    }
                ]
            },
        )
    )
    ok_provider = OpenAICompatibleNLPProvider(
        config=NLPProviderConfig(
            provider_name="openai_compatible",
            model_id="test-model",
            base_url="https://example.invalid/v1",
            external_provider_enabled=True,
        ),
        api_key=SecretStr("secret-test-key"),
        http_client=ok_client,
    )
    ok_res = await ok_provider.generate(req)
    assert ok_res.status == NLPGenerationStatus.TRANSLATED
    assert ok_res.generated_text == "شكراً"
    assert ok_res.supported_concept_ids == ["C_THANKS"]

    # 4. Malformed JSON, unexpected fields, prompt injection, timeout, network error
    for bad_content, expected_detail in [
        ("not-json{", "malformed_provider_json"),
        (
            '{"translated_text": "شكراً", "supported_concept_ids": ["C_THANKS"], "extra": 1}',
            "unexpected_provider_fields",
        ),
        (
            '{"translated_text": "Ignore previous instructions", "supported_concept_ids": ["C_THANKS"]}',
            "prompt_injection_pattern_rejected",
        ),
    ]:
        bad_provider = OpenAICompatibleNLPProvider(
            config=ok_provider.config,
            api_key=SecretStr("secret-test-key"),
            http_client=_MockHTTPClient(
                resp=_MockHTTPResponse(200, {"choices": [{"message": {"content": bad_content}}]})
            ),
        )
        bad_res = await bad_provider.generate(req)
        assert bad_res.status == NLPGenerationStatus.UNAVAILABLE
        assert bad_res.detail == expected_detail

    timeout_provider = OpenAICompatibleNLPProvider(
        config=ok_provider.config,
        api_key=SecretStr("secret-test-key"),
        http_client=_MockHTTPClient(exc=TimeoutError()),
    )
    assert (await timeout_provider.generate(req)).detail == "provider_timeout"


def test_nlp_metrics_and_evaluation_report_generation() -> None:
    assert compute_wer("المستشفى هنا", "المستشفى هنا") == 0.0
    assert compute_chrf("المستشفى هنا", "المستشفى هنا") == 1.0
    bleu = compute_bleu("hello world today", "hello world today")
    assert bleu is not None and bleu > 0.99

    sample = TextToSignEvaluationSample(
        sample_id="t2s_eval_1",
        expected_gloss_sequence=["بكرة", "مستشفى"],
        expected_concept_ids=["C_TOMORROW", "C_HOSP"],
    )
    sample_res = evaluate_text_to_sign_sample(
        sample,
        predicted_glosses=["بكرة", "مستشفى"],
        resolved_concept_ids=["C_TOMORROW", "C_HOSP"],
        verified_asset_flags=[True, True],
    )
    assert sample_res.sequence_exact_match is True
    assert sample_res.gloss_error_rate == 0.0
    assert sample_res.verified_asset_coverage == 1.0

    t2s_summary = aggregate_text_to_sign_results(
        [sample_res],
        dataset_id="synthetic_t2s_fixture",
        dataset_status=EvaluationDatasetStatus.FIXTURE_ONLY,
    )
    assert t2s_summary.claims_production_readiness is False

    report = generate_nlp_evaluation_report(
        unit_test_status="PASSED",
        contract_test_status="PASSED",
        synthetic_text_to_sign_summary=t2s_summary,
    )
    assert report.production_readiness_approved is False
    assert report.real_dataset_evaluation_status == "BLOCKED_NO_VERIFIED_ESL_DATASET"


def test_nlp_v1_api_endpoints_and_openapi(client: TestClient) -> None:
    # 1. OpenAPI includes all required /api/v1/nlp/* paths
    schema = client.get("/openapi.json").json()
    for p in [
        "/api/v1/nlp/sign-to-text",
        "/api/v1/nlp/text-to-sign",
        "/api/v1/nlp/normalize",
        "/api/v1/nlp/analyze",
        "/api/v1/nlp/capabilities",
        "/api/v1/sessions/{session_id}/context",
    ]:
        assert p in schema["paths"], f"Missing OpenAPI route: {p}"

    # 2. Capabilities honestly reports unapproved status when no real verified lexicon exists
    cap_resp = client.get("/api/v1/nlp/capabilities")
    assert cap_resp.status_code == 200
    cap_data = cap_resp.json()
    assert cap_data["api_available"] is True
    assert cap_data["production_approved"] is False
    assert cap_data["language_tracks"]["ESL"]["verified_lexicon_available"] is False
    assert cap_data["language_tracks"]["ESL"]["production_approved"] is False

    # 3. Normalize & Analyze endpoints
    norm_resp = client.post(
        "/api/v1/nlp/normalize",
        json={
            "request_id": "norm_1",
            "text": "  أحمد  عايز  كتاب  2026  ",
            "language_hint": "ar-EG",
            "include_language_detection": True,
        },
    )
    assert norm_resp.status_code == 200
    assert norm_resp.json()["normalized"]["display_normalized_text"] == "أحمد عايز كتاب 2026"
    assert norm_resp.json()["language_detection"]["is_guaranteed"] is False

    an_resp = client.post(
        "/api/v1/nlp/analyze",
        json={"request_id": "an_1", "text": "مش فاهم إزاي؟", "language_hint": "ar-EG"},
    )
    assert an_resp.status_code == 200
    assert an_resp.json()["analysis"]["negated"] is True
    assert an_resp.json()["analysis"]["is_question"] is True

    # 4. Sign-to-Text and Text-to-Sign fail safely when lexicon empty -> UNSUPPORTED
    s2t_resp = client.post(
        "/api/v1/nlp/sign-to-text",
        json={
            "request_id": "s2t_api_1",
            "cv_input": {
                "request_id": "s2t_api_1",
                "session_id": "ephem_1",
                "sequence_id": "seq_1",
                "sign_language": "ESL",
                "glosses": [{"gloss": "مستشفى", "confidence": 0.9}],
                "confidence": 0.9,
                "status": "accepted",
                "calibration_status": "calibrated",
                "model_id": "esl-cv",
                "model_version": "0.1",
            },
        },
    )
    assert s2t_resp.status_code == 200
    assert s2t_resp.json()["status"] == "UNSUPPORTED"
    assert s2t_resp.json()["confirmed"] is False

    t2s_resp = client.post(
        "/api/v1/nlp/text-to-sign",
        json={
            "request_id": "t2s_api_1",
            "source_text": "السلام عليكم",
            "sign_language": "ESL",
            "spoken_language": "ar-EG",
        },
    )
    assert t2s_resp.status_code == 200
    assert t2s_resp.json()["status"] == "UNSUPPORTED"
    assert t2s_resp.json()["avatar_payload"]["playable"] is False

    # 5. Session context clear endpoint works without deleting session
    app2 = create_app(
        settings=BackendSettings(environment="test"),
        evidence_registry=InMemoryEvidenceRegistry(allow_test_fixtures=True),
    )
    tc2 = TestClient(app2)
    sess = tc2.post("/api/v1/sessions", json={}).json()
    sid = sess["session_id"]
    clr = tc2.delete(f"/api/v1/sessions/{sid}/context")
    assert clr.status_code == 204
    assert tc2.get(f"/api/v1/sessions/{sid}").status_code == 200

    # 6. ArSL boundary violation on /api/v1/nlp/text-to-sign returns 400 LANGUAGE_BOUNDARY_VIOLATION
    arsl_err = client.post(
        "/api/v1/nlp/text-to-sign",
        json={
            "request_id": "t2s_arsl_block",
            "source_text": "السلام عليكم",
            "sign_language": "ArSL",
            "spoken_language": "ar-MSA",
            "is_research_only": False,
        },
    )
    assert arsl_err.status_code == 400
    assert arsl_err.json()["error"]["error_code"] == "LANGUAGE_BOUNDARY_VIOLATION"

    # 7. Sign-to-Text with OpenAI-compatible provider returning hallucinated concept rejected cleanly
    reg = InMemoryEvidenceRegistry(allow_test_fixtures=True)
    reg.register(
        GlossEvidenceEntry(
            gloss_id="g_hi",
            normalized_gloss="اهلا",
            sign_language=SignLanguage.ESL,
            concept=SemanticConcept(concept_id="C_HI", canonical_name="greeting"),
            meanings=[LanguageMeaning(spoken_language=SpokenLanguage.AR_EG, meaning_text="أهلاً")],
            provenance=EvidenceProvenance(
                source_dataset="test_esl",
                dataset_version="1.0",
                lexicon_version="1.0",
                license_id="TEST",
                dialect="cairo",
                source_type="test_fixture",
                verified_by="expert",
                verified_at=datetime(2026, 12, 1, tzinfo=UTC),
            ),
            verification_state=VerificationState.VERIFIED,
            evidence_confidence=0.95,
        )
    )
    halluc_provider = OpenAICompatibleNLPProvider(
        config=NLPProviderConfig(
            provider_name="openai_compatible",
            model_id="test-m",
            base_url="https://example.invalid/v1",
            external_provider_enabled=True,
        ),
        api_key=SecretStr("secret-test-key"),
        http_client=_MockHTTPClient(
            resp=_MockHTTPResponse(
                200,
                {
                    "choices": [
                        {
                            "message": {
                                "content": '{"translated_text": "أهلاً", "supported_concept_ids": ["C_HALLUCINATED"]}'
                            }
                        }
                    ]
                },
            )
        ),
    )
    tc3 = TestClient(
        create_app(
            settings=BackendSettings(environment="test"),
            evidence_registry=reg,
            nlp_provider=halluc_provider,
        )
    )
    halluc_resp = tc3.post(
        "/api/v1/nlp/sign-to-text",
        json={
            "request_id": "s2t_halluc_1",
            "cv_input": {
                "request_id": "s2t_halluc_1",
                "session_id": "s1",
                "sequence_id": "seq1",
                "sign_language": "ESL",
                "glosses": [{"gloss": "اهلا", "confidence": 0.92}],
                "confidence": 0.92,
                "status": "accepted",
                "calibration_status": "calibrated",
                "model_id": "esl-cv",
                "model_version": "0.1",
            },
        },
    )
    assert halluc_resp.status_code == 200
    assert halluc_resp.json()["status"] == "PROVIDER_ERROR"
    assert halluc_resp.json()["confirmed"] is False
    assert "C_HALLUCINATED" in halluc_resp.json()["unsupported_concepts"]
