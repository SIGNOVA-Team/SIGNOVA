"""FastAPI TestClient integration tests for Step 06 routes, OpenAPI, and errors."""

from __future__ import annotations

from fastapi.testclient import TestClient

from backend.app.config import BackendSettings
from backend.app.main import create_app
from backend.app.schemas.system import StandardErrorResponse
from backend.tests.conftest import ManualClock


def test_health_and_readiness_endpoints(client: TestClient) -> None:
    health_resp = client.get("/api/v1/health", headers={"X-Request-ID": "req-health-1"})
    assert health_resp.status_code == 200
    assert health_resp.headers["X-Request-ID"] == "req-health-1"
    health_data = health_resp.json()
    assert health_data["status"] == "ok"
    assert health_data["service"] == "signova-backend"
    assert health_data["environment"] == "test"

    ready_resp = client.get("/api/v1/ready")
    assert ready_resp.status_code == 200
    ready_data = ready_resp.json()
    assert ready_data["status"] == "degraded"
    assert ready_data["api_status"] == "ready"
    assert ready_data["checks"]["session_store"]["status"] == "ready"
    assert ready_data["checks"]["cv_boundary"]["status"] == "ready"
    assert ready_data["checks"]["esl_evidence_registry"]["status"] == "not_configured"
    assert ready_data["checks"]["nlp_provider"]["status"] == "not_configured"
    assert ready_data["checks"]["grounding_verifier"]["status"] == "not_configured"
    assert ready_data["checks"]["asr_provider"]["status"] == "not_configured"
    assert ready_data["checks"]["tts_provider"]["status"] == "not_configured"
    assert ready_data["checks"]["sign_generation"]["status"] == "not_configured"
    assert ready_data["capabilities"]["core_api"]["status"] == "ready"
    assert ready_data["capabilities"]["sign_to_text_esl"]["status"] == "not_configured"
    assert ready_data["capabilities"]["sign_to_speech_esl"]["status"] == "not_configured"
    assert ready_data["capabilities"]["speech_to_sign_esl"]["status"] == "not_configured"


def test_openapi_schema_generation(client: TestClient) -> None:
    resp = client.get("/openapi.json")
    assert resp.status_code == 200
    schema = resp.json()
    assert schema["info"]["title"] == "SIGNOVA Backend Core API"
    paths = schema["paths"]
    assert "/api/v1/health" in paths
    assert "/api/v1/ready" in paths
    assert "/api/v1/sessions" in paths
    assert "/api/v1/sessions/{session_id}" in paths
    assert "/api/v1/translate/sign-to-text" in paths


def test_session_lifecycle_and_expiration_via_api(
    client: TestClient,
    manual_clock: ManualClock,
) -> None:
    create_resp = client.post(
        "/api/v1/sessions",
        json={
            "language_pair": {
                "sign_language": "ESL",
                "spoken_language": "ar-EG",
                "is_research_only": False,
            },
            "client_locale": "ar-EG",
        },
    )
    assert create_resp.status_code == 201
    created = create_resp.json()
    session_id = created["session_id"]
    assert created["status"] == "active"
    assert created["language_pair"]["sign_language"] == "ESL"
    assert created["language_pair"]["spoken_language"] == "ar-EG"

    get_resp = client.get(f"/api/v1/sessions/{session_id}")
    assert get_resp.status_code == 200
    assert get_resp.json()["session_id"] == session_id

    # Advance deterministic clock beyond 60s TTL -> session expires cleanly.
    manual_clock.advance(65)
    expired_resp = client.get(f"/api/v1/sessions/{session_id}")
    assert expired_resp.status_code == 404
    err = StandardErrorResponse.model_validate(expired_resp.json())
    assert err.error.error_code == "SESSION_NOT_FOUND"

    # Create and explicitly delete a second session.
    create_second = client.post("/api/v1/sessions", json={})
    assert create_second.status_code == 201
    second_id = create_second.json()["session_id"]

    delete_resp = client.delete(f"/api/v1/sessions/{second_id}")
    assert delete_resp.status_code == 204

    after_delete = client.get(f"/api/v1/sessions/{second_id}")
    assert after_delete.status_code == 404


def test_invalid_session_and_standard_error_responses(client: TestClient) -> None:
    missing_resp = client.get(
        "/api/v1/sessions/nonexistent_id",
        headers={"X-Request-ID": "req-err-404"},
    )
    assert missing_resp.status_code == 404
    assert missing_resp.headers["X-Request-ID"] == "req-err-404"
    err_404 = StandardErrorResponse.model_validate(missing_resp.json())
    assert err_404.request_id == "req-err-404"
    assert err_404.error.error_code == "SESSION_NOT_FOUND"

    delete_missing = client.delete("/api/v1/sessions/nonexistent_id")
    assert delete_missing.status_code == 404
    assert StandardErrorResponse.model_validate(delete_missing.json()).error.error_code == (
        "SESSION_NOT_FOUND"
    )

    # Attempting ArSL without is_research_only=True triggers 422 StandardErrorResponse.
    arsl_invalid = client.post(
        "/api/v1/sessions",
        json={
            "language_pair": {
                "sign_language": "ArSL",
                "spoken_language": "ar-MSA",
                "is_research_only": False,
            }
        },
    )
    assert arsl_invalid.status_code == 422
    err_422 = StandardErrorResponse.model_validate(arsl_invalid.json())
    assert err_422.error.error_code == "VALIDATION_ERROR"


def test_cors_and_unhandled_exception_safety() -> None:
    app = create_app(
        settings=BackendSettings(
            environment="test",
            cors_origins=["http://localhost:5173"],
        )
    )

    @app.get("/api/v1/_test-boom")
    async def _boom() -> None:
        raise RuntimeError("secret_internal_detail_should_not_leak")

    with TestClient(app, raise_server_exceptions=False) as test_client:
        cors_resp = test_client.options(
            "/api/v1/health",
            headers={
                "Origin": "http://localhost:5173",
                "Access-Control-Request-Method": "GET",
            },
        )
        assert cors_resp.status_code == 200
        assert cors_resp.headers["access-control-allow-origin"] == "http://localhost:5173"

        boom_resp = test_client.get("/api/v1/_test-boom")
        assert boom_resp.status_code == 500
        err_500 = StandardErrorResponse.model_validate(boom_resp.json())
        assert err_500.error.error_code == "INTERNAL_SERVER_ERROR"
        assert "secret_internal_detail_should_not_leak" not in boom_resp.text


def test_invalid_request_id_header_is_replaced(client: TestClient) -> None:
    malicious_id = "bad id with spaces & <script>"
    resp = client.get("/api/v1/health", headers={"X-Request-ID": malicious_id})
    assert resp.status_code == 200
    returned_id = resp.headers["X-Request-ID"]
    assert returned_id != malicious_id
    assert len(returned_id) == 32


def test_sign_to_text_translation_boundary_route(client: TestClient) -> None:
    session_resp = client.post("/api/v1/sessions", json={})
    assert session_resp.status_code == 201
    session_id = session_resp.json()["session_id"]

    # With empty evidence registry & unconfigured NLP provider, returns explicit unavailable.
    translate_resp = client.post(
        "/api/v1/translate/sign-to-text",
        json={
            "request_id": "req_api_tr_1",
            "session_id": session_id,
            "direction": "sign_to_speech",
            "language_pair": {
                "sign_language": "ESL",
                "spoken_language": "ar-EG",
                "is_research_only": False,
            },
            "cv_prediction": {
                "request_id": "req_api_tr_1",
                "session_id": session_id,
                "timestamp_ms": 1765000000000,
                "sign_language": "ESL",
                "is_research_only": False,
                "status": "accepted",
                "confidence": 0.90,
                "model_id": "cv_boundary_fixture",
                "model_version": "0.1.0",
                "calibration_status": "calibrated",
                "calibration_version": "cal_v1",
                "vocabulary_version": "fixture_vocab_v1",
                "preprocessing_version": "fixture_prep_v1",
                "glosses": [{"gloss": "SIGN_PLACEHOLDER_1", "confidence": 0.90}],
                "quality_flags": [],
            },
        },
    )
    assert translate_resp.status_code == 200
    body = translate_resp.json()
    assert body["status"] == "unavailable"
    assert body["confirmed"] is False
    assert body["translated_text"] is None

    # Unknown session returns 404 StandardErrorResponse.
    missing_sess_resp = client.post(
        "/api/v1/translate/sign-to-text",
        json={
            "request_id": "req_api_tr_2",
            "session_id": "sess_missing",
            "direction": "sign_to_speech",
            "language_pair": {
                "sign_language": "ESL",
                "spoken_language": "ar-EG",
                "is_research_only": False,
            },
            "cv_prediction": {
                "request_id": "req_api_tr_2",
                "session_id": "sess_missing",
                "timestamp_ms": 1765000000000,
                "sign_language": "ESL",
                "is_research_only": False,
                "status": "accepted",
                "confidence": 0.90,
                "model_id": "cv_boundary_fixture",
                "model_version": "0.1.0",
                "calibration_status": "calibrated",
                "vocabulary_version": "fixture_vocab_v1",
                "preprocessing_version": "fixture_prep_v1",
                "glosses": [{"gloss": "SIGN_PLACEHOLDER_1", "confidence": 0.90}],
                "quality_flags": [],
            },
        },
    )
    assert missing_sess_resp.status_code == 404
    assert StandardErrorResponse.model_validate(missing_sess_resp.json()).error.error_code == (
        "SESSION_NOT_FOUND"
    )

    # Test 18 (API): Wrong direction speech_to_sign on sign-to-text route returns HTTP 422.
    wrong_dir_resp = client.post(
        "/api/v1/translate/sign-to-text",
        json={
            "request_id": "req_api_tr_wrong_dir",
            "session_id": session_id,
            "direction": "speech_to_sign",
            "language_pair": {
                "sign_language": "ESL",
                "spoken_language": "ar-EG",
                "is_research_only": False,
            },
            "source_text": "أهلا",
        },
    )
    assert wrong_dir_resp.status_code == 422
    assert StandardErrorResponse.model_validate(wrong_dir_resp.json()).error.error_code == (
        "INVALID_TRANSLATION_DIRECTION"
    )


def test_arsl_research_session_rejected_on_production_sign_to_text_route() -> None:
    app = create_app(
        settings=BackendSettings(
            environment="test",
            allow_arsl_research_sessions=True,
            cors_origins=["http://localhost:5173"],
        )
    )
    with TestClient(app) as test_client:
        sess_resp = test_client.post(
            "/api/v1/sessions",
            json={
                "language_pair": {
                    "sign_language": "ArSL",
                    "spoken_language": "ar-MSA",
                    "is_research_only": True,
                }
            },
        )
        assert sess_resp.status_code == 201
        session_id = sess_resp.json()["session_id"]

        tr_resp = test_client.post(
            "/api/v1/translate/sign-to-text",
            json={
                "request_id": "req_arsl_block",
                "session_id": session_id,
                "direction": "sign_to_speech",
                "language_pair": {
                    "sign_language": "ArSL",
                    "spoken_language": "ar-MSA",
                    "is_research_only": True,
                },
                "cv_prediction": {
                    "request_id": "req_arsl_block",
                    "session_id": session_id,
                    "timestamp_ms": 1765000000000,
                    "sign_language": "ArSL",
                    "is_research_only": True,
                    "status": "accepted",
                    "confidence": 0.90,
                    "model_id": "karsl_research_stub",
                    "model_version": "0.1.0",
                    "calibration_status": "calibrated",
                    "vocabulary_version": "karsl_v1",
                    "preprocessing_version": "pose_v1",
                    "glosses": [{"gloss": "ARSL_SIGN_1", "confidence": 0.90}],
                    "quality_flags": [],
                },
            },
        )
        assert tr_resp.status_code == 400
        assert StandardErrorResponse.model_validate(tr_resp.json()).error.error_code == (
            "LANGUAGE_BOUNDARY_VIOLATION"
        )
