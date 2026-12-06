"""Unit, orchestration, and adversarial tests for Step 07.4 NLP Foundation."""

from __future__ import annotations

import asyncio
import io
import json
import logging
from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from backend.app.cv_boundary.validator import CVBoundaryService
from backend.app.errors import InvalidTranslationDirectionError, LanguageBoundaryError
from backend.app.logging import JsonFormatter
from backend.app.nlp.evaluation import (
    BenchmarkSummary,
    EvaluationDatasetStatus,
    EvaluationSample,
    HumanEvaluationSignOff,
    ReleaseThresholdPolicy,
    SampleEvaluationResult,
    aggregate_benchmark_results,
    compute_linear_percentile,
    evaluate_sample_response,
    sequence_token_f1,
)
from backend.app.nlp.evidence import (
    EvidenceProvenance,
    GlossEvidenceEntry,
    InMemoryEvidenceRegistry,
    LanguageMeaning,
    SemanticConcept,
    VerificationState,
)
from backend.app.nlp.normalization import GlossNormalizer, normalize_gloss_text
from backend.app.nlp.provider import (
    NLPGenerationStatus,
    NLPProvider,
    NLPProviderConfig,
    NLPProviderRequest,
    NLPProviderResult,
    NotConfiguredNLPProvider,
)
from backend.app.nlp.service import SignToTextTranslationService
from backend.app.nlp.validator import (
    GroundingVerdict,
    SemanticGroundingVerifier,
    TranslationOutputValidator,
    UnconfiguredGroundingVerifier,
)
from backend.app.schemas.common import (
    LanguagePair,
    SignLanguage,
    SpokenLanguage,
    TranslationDirection,
)
from backend.app.schemas.cv import CVPredictionEvent, GlossPrediction
from backend.app.schemas.session import ContextTurn, SessionCreateRequest
from backend.app.schemas.system import ComponentReadiness, ComponentStatus
from backend.app.schemas.translation import (
    TranslationProviderStatus,
    TranslationRequest,
    TranslationResponse,
)
from backend.app.sessions.store import InMemorySessionStore
from backend.tests.conftest import ManualClock


def _make_cv_event(
    *,
    request_id: str = "req_nlp_1",
    session_id: str = "sess_nlp_1",
    sign_language: str = "ESL",
    is_research_only: bool = False,
    status: str = "accepted",
    confidence: float = 0.92,
    calibration_status: str = "calibrated",
    glosses: list[dict[str, object]] | None = None,
    rejection_reason: str | None = None,
    quality_flags: list[str] | None = None,
) -> CVPredictionEvent:
    default_glosses = [
        {
            "gloss": "TEST_FIXTURE_GLOSS_1",
            "confidence": 0.92,
            "start_ms": 100,
            "end_ms": 500,
        }
    ]
    return CVPredictionEvent.model_validate(
        {
            "request_id": request_id,
            "session_id": session_id,
            "timestamp_ms": 1765000000000,
            "window_start_ms": 1764999999000,
            "window_end_ms": 1765000000000,
            "sign_language": sign_language,
            "is_research_only": is_research_only,
            "status": status,
            "confidence": confidence,
            "model_id": "cv_boundary_fixture",
            "model_version": "0.1.0",
            "calibration_status": calibration_status,
            "calibration_version": "cal_v1" if calibration_status == "calibrated" else None,
            "vocabulary_version": "fixture_vocab_v1",
            "preprocessing_version": "fixture_prep_v1",
            "glosses": default_glosses if glosses is None else glosses,
            "quality_flags": quality_flags or [],
            "rejection_reason": rejection_reason,
        }
    )


def _make_evidence_entry(
    *,
    gloss_id: str = "FIXTURE_GLOSS_001",
    normalized_gloss: str = "TEST_FIXTURE_GLOSS_1",
    sign_language: SignLanguage = SignLanguage.ESL,
    is_research_only: bool = False,
    concept_id: str = "CONCEPT_FIXTURE_1",
    spoken_language: SpokenLanguage = SpokenLanguage.AR_EG,
    meaning_text: str = "مثال تجريبي مصري",
    source_dataset: str = "unit_test_fixture_only",
    dataset_version: str = "0.0.0-fixture",
    lexicon_version: str = "0.0.0-fixture",
    license_id: str = "fixture-only",
    dialect: str = "egyptian",
    source_type: str = "test_fixture",
    verified_by: str | None = "fixture_reviewer",
    verified_at: datetime | None = datetime(2026, 12, 6, 12, 0, tzinfo=UTC),
    verification_state: VerificationState = VerificationState.VERIFIED,
) -> GlossEvidenceEntry:
    return GlossEvidenceEntry(
        gloss_id=gloss_id,
        normalized_gloss=normalized_gloss,
        sign_language=sign_language,
        is_research_only=is_research_only,
        concept=SemanticConcept(
            concept_id=concept_id,
            canonical_name=f"concept_{concept_id.lower()}",
            domain="test_fixture",
        ),
        meanings=[
            LanguageMeaning(
                spoken_language=spoken_language,
                meaning_text=meaning_text,
                language_register="egyptian_colloquial"
                if spoken_language == SpokenLanguage.AR_EG
                else "standard",
            )
        ],
        provenance=EvidenceProvenance(
            source_dataset=source_dataset,
            dataset_version=dataset_version,
            lexicon_version=lexicon_version,
            license_id=license_id,
            dialect=dialect,
            source_type=source_type,  # type: ignore[arg-type]
            verified_by=verified_by,
            verified_at=verified_at,
        ),
        verification_state=verification_state,
        evidence_confidence=0.95,
    )


class _TestFixtureProvider:
    """In-memory test-only NLPProvider fixture (never used as production model)."""

    def __init__(
        self,
        *,
        result_text: str | None = "مثال تجريبي مصري",
        concept_ids: list[str] | None = None,
        status: NLPGenerationStatus = NLPGenerationStatus.TRANSLATED,
        delay_seconds: float = 0.0,
        raise_exception: Exception | None = None,
        timeout_seconds: float = 1.0,
    ) -> None:
        self._config = NLPProviderConfig(
            provider_name="test_fixture_provider",
            model_id="fixture-only",
            model_version="0.0.0-fixture",
            timeout_seconds=timeout_seconds,
            max_context_turns=5,
        )
        self.result_text = result_text
        self.concept_ids = concept_ids
        self.status = status
        self.delay_seconds = delay_seconds
        self.raise_exception = raise_exception
        self.seen_requests: list[NLPProviderRequest] = []

    @property
    def config(self) -> NLPProviderConfig:
        return self._config

    async def health(self) -> ComponentReadiness:
        return ComponentReadiness(status=ComponentStatus.READY, detail="test fixture only")

    async def generate(self, request: NLPProviderRequest) -> NLPProviderResult:
        self.seen_requests.append(request)
        if self.delay_seconds > 0:
            await asyncio.sleep(self.delay_seconds)
        if self.raise_exception is not None:
            raise self.raise_exception
        ids = (
            self.concept_ids
            if self.concept_ids is not None
            else [entry.concept.concept_id for entry in request.semantic_evidence]
        )
        return NLPProviderResult(
            provider_name=self._config.provider_name,
            model_version=self._config.model_version,
            status=self.status,
            generated_text=self.result_text,
            supported_concept_ids=ids,
            confidence=0.90,
            latency_ms=2.5,
        )


class _TestFixtureGroundingVerifier:
    """Test-only SemanticGroundingVerifier explicitly marked is_test_fixture=True."""

    def __init__(
        self,
        *,
        grounded: bool = True,
        reason: str | None = None,
        unsupported_claims: list[str] | None = None,
        delay_seconds: float = 0.0,
        timeout_seconds: float = 1.0,
        raise_exception: Exception | None = None,
        is_test_fixture: bool = True,
    ) -> None:
        self._grounded = grounded
        self._reason = reason
        self._unsupported_claims = unsupported_claims or []
        self._delay_seconds = delay_seconds
        self._timeout_seconds = timeout_seconds
        self._raise_exception = raise_exception
        self._is_test_fixture = is_test_fixture

    @property
    def verifier_id(self) -> str:
        return "test_fixture_grounding_verifier"

    @property
    def is_test_fixture(self) -> bool:
        return self._is_test_fixture

    @property
    def timeout_seconds(self) -> float:
        return self._timeout_seconds

    async def health(self) -> ComponentReadiness:
        return ComponentReadiness(status=ComponentStatus.READY, detail="test fixture verifier")

    async def verify(self, **_: object) -> GroundingVerdict:
        if self._delay_seconds > 0:
            await asyncio.sleep(self._delay_seconds)
        if self._raise_exception is not None:
            raise self._raise_exception
        return GroundingVerdict(
            grounded=self._grounded,
            reason=self._reason,
            unsupported_claims=self._unsupported_claims,
        )


def test_arabic_letter_distinctions_and_original_preservation() -> None:
    normalizer = GlossNormalizer()
    for first, second in (("على", "علي"), ("سنة", "سنه"), ("أكل", "آكل"), ("إلى", "الى")):
        norm_a, key_a = normalize_gloss_text(first, sign_language=SignLanguage.ESL)
        norm_b, key_b = normalize_gloss_text(second, sign_language=SignLanguage.ESL)
        assert norm_a != norm_b
        assert key_a != key_b

    raw_preds = [
        GlossPrediction(
            gloss="  \u200fأَهْلاً\u0640   بِكُمْ  ",
            confidence=0.95,
            start_ms=10,
            end_ms=120,
        ),
        GlossPrediction(gloss="إِزَّيَّك", confidence=0.91, start_ms=130, end_ms=250),
    ]
    result = normalizer.normalize_sequence(raw_preds, sign_language=SignLanguage.ESL)
    assert [t.index for t in result.tokens] == [0, 1]
    assert [t.original_gloss for t in result.tokens] == [
        "  \u200fأَهْلاً\u0640   بِكُمْ  ",
        "إِزَّيَّك",
    ]
    assert [t.normalized_gloss for t in result.tokens] == ["أهلا بكم", "إزيك"]
    assert (result.tokens[0].start_ms, result.tokens[0].end_ms) == (10, 120)
    assert (result.tokens[1].start_ms, result.tokens[1].end_ms) == (130, 250)


def test_asl_gloss_containing_arabic_characters_rejected() -> None:
    normalizer = GlossNormalizer()
    with pytest.raises(LanguageBoundaryError, match="Arabic script"):
        normalize_gloss_text("HELLO مرحبا", sign_language=SignLanguage.ASL)
    with pytest.raises(LanguageBoundaryError, match="Arabic script"):
        normalizer.normalize_sequence(
            [GlossPrediction(gloss="مثال", confidence=0.9)],
            sign_language=SignLanguage.ASL,
        )


def test_multi_dataset_provenance_and_conflict_detection() -> None:
    """Phase 9: Multiple source_datasets allowed per bundle; conflicts/mixed bundles rejected."""
    entry_ds1 = _make_evidence_entry(
        gloss_id="G1",
        normalized_gloss="SIGN_ONE",
        concept_id="C1",
        source_dataset="esl_curated_part_a",
        dataset_version="1.0.0",
        lexicon_version="esl_bundle_v1",
        license_id="CC-BY-NC-4.0",
        dialect="egyptian_cairo",
        source_type="curated_lexicon",
    )
    entry_ds2 = _make_evidence_entry(
        gloss_id="G2",
        normalized_gloss="SIGN_TWO",
        concept_id="C2",
        source_dataset="esl_curated_part_b",
        dataset_version="2.3.0",
        lexicon_version="esl_bundle_v1",
        license_id="CC-BY-4.0",
        dialect="egyptian_delta",
        source_type="annotated_corpus",
    )
    registry = InMemoryEvidenceRegistry([entry_ds1, entry_ds2])
    assert registry.lexicon_version(SignLanguage.ESL) == "esl_bundle_v1"
    assert registry.has_verified_entries(SignLanguage.ESL) is True

    # Idempotent registration allowed; conflicting concept rejected.
    registry.register(entry_ds1.model_copy(deep=True))
    with pytest.raises(ValueError, match="Conflicting semantic evidence"):
        registry.register(
            _make_evidence_entry(
                gloss_id="G1_ALT",
                normalized_gloss="SIGN_ONE",
                concept_id="C_CONFLICT",
                source_dataset="esl_curated_part_a",
                dataset_version="1.0.0",
                lexicon_version="esl_bundle_v1",
                source_type="curated_lexicon",
            )
        )

    # Mixing dataset_version for the SAME source_dataset fails.
    with pytest.raises(ValueError, match="Mixed dataset_version"):
        registry.register(
            _make_evidence_entry(
                gloss_id="G3",
                normalized_gloss="SIGN_THREE",
                concept_id="C3",
                source_dataset="esl_curated_part_a",
                dataset_version="1.1.0",
                lexicon_version="esl_bundle_v1",
                source_type="curated_lexicon",
            )
        )

    # Mixing lexicon_version bundle fails.
    with pytest.raises(ValueError, match="Mixed lexicon_version"):
        registry.register(
            _make_evidence_entry(
                gloss_id="G4",
                normalized_gloss="SIGN_FOUR",
                concept_id="C4",
                source_dataset="esl_curated_part_c",
                dataset_version="1.0.0",
                lexicon_version="esl_bundle_v2",
                source_type="curated_lexicon",
            )
        )


def test_verified_metadata_and_test_fixture_restriction() -> None:
    with pytest.raises(ValidationError, match="verified_by"):
        _make_evidence_entry(verification_state=VerificationState.VERIFIED, verified_by=None)
    with pytest.raises(ValidationError, match="verified_at"):
        _make_evidence_entry(verification_state=VerificationState.VERIFIED, verified_at=None)
    with pytest.raises(ValueError, match="test_fixture provenance is restricted"):
        InMemoryEvidenceRegistry([_make_evidence_entry(source_type="test_fixture")])


def test_same_gloss_isolated_across_languages() -> None:
    esl_entry = _make_evidence_entry(
        gloss_id="ESL_G1",
        normalized_gloss="SHARED_TOKEN",
        sign_language=SignLanguage.ESL,
        concept_id="CONCEPT_ESL",
        spoken_language=SpokenLanguage.AR_EG,
        meaning_text="معنى مصري",
    )
    asl_entry = _make_evidence_entry(
        gloss_id="ASL_G1",
        normalized_gloss="SHARED_TOKEN",
        sign_language=SignLanguage.ASL,
        concept_id="CONCEPT_ASL",
        spoken_language=SpokenLanguage.EN,
        meaning_text="American English meaning",
        dialect="american",
    )
    arsl_entry = _make_evidence_entry(
        gloss_id="ARSL_G1",
        normalized_gloss="SHARED_TOKEN",
        sign_language=SignLanguage.ARSL,
        is_research_only=True,
        concept_id="CONCEPT_ARSL",
        spoken_language=SpokenLanguage.AR_MSA,
        meaning_text="معنى عربي بحثي",
        source_dataset="karsl_research_only",
        dialect="saudi_research",
    )
    registry = InMemoryEvidenceRegistry(
        [esl_entry, asl_entry, arsl_entry],
        allow_test_fixtures=True,
    )
    normalizer = GlossNormalizer()
    esl_tok = normalizer.normalize_sequence(
        [GlossPrediction(gloss="SHARED_TOKEN", confidence=0.9)], sign_language=SignLanguage.ESL
    ).tokens
    asl_tok = normalizer.normalize_sequence(
        [GlossPrediction(gloss="SHARED_TOKEN", confidence=0.9)], sign_language=SignLanguage.ASL
    ).tokens
    assert [
        e.concept.concept_id
        for e in registry.resolve(
            esl_tok, sign_language=SignLanguage.ESL, target_spoken_language=SpokenLanguage.AR_EG
        ).resolved_entries
    ] == ["CONCEPT_ESL"]
    assert [
        e.concept.concept_id
        for e in registry.resolve(
            asl_tok, sign_language=SignLanguage.ASL, target_spoken_language=SpokenLanguage.EN
        ).resolved_entries
    ] == ["CONCEPT_ASL"]


@pytest.mark.anyio
async def test_mandatory_semantic_grounding_fails_closed_every_way() -> None:
    """Phase 1: Missing, unconfigured, timeout, exception, grounded=False, unsupported_claims."""
    store = InMemorySessionStore(clock=ManualClock())
    session = await store.create(SessionCreateRequest())
    registry = InMemoryEvidenceRegistry([_make_evidence_entry()], allow_test_fixtures=True)
    provider = _TestFixtureProvider(result_text="مثال تجريبي مصري")

    def _req(rid: str) -> TranslationRequest:
        return TranslationRequest(
            request_id=rid,
            session_id=session.session_id,
            direction=TranslationDirection.SIGN_TO_SPEECH,
            language_pair=LanguagePair(),
            cv_prediction=_make_cv_event(request_id=rid, session_id=session.session_id),
        )

    # 1. Missing verifier (defaults to UnconfiguredGroundingVerifier) -> fails closed.
    assert isinstance(UnconfiguredGroundingVerifier(), SemanticGroundingVerifier)
    default_service = SignToTextTranslationService(
        cv_boundary=CVBoundaryService(acceptance_threshold=0.75),
        session_store=store,
        evidence_registry=registry,
        nlp_provider=provider,
        allow_test_fixtures=True,
    )
    r_missing = await default_service.translate_sign_to_text(_req("req_g_missing"))
    assert r_missing.status == TranslationProviderStatus.UNAVAILABLE
    assert r_missing.confirmed is False
    assert r_missing.translated_text is None
    assert r_missing.uncertainty_reason == "semantic_grounding_verifier_not_configured"

    # 2. Timeout -> fails closed.
    timeout_service = SignToTextTranslationService(
        cv_boundary=CVBoundaryService(acceptance_threshold=0.75),
        session_store=store,
        evidence_registry=registry,
        nlp_provider=provider,
        grounding_verifier=_TestFixtureGroundingVerifier(delay_seconds=0.2, timeout_seconds=0.02),
        allow_test_fixtures=True,
    )
    r_to = await timeout_service.translate_sign_to_text(_req("req_g_to"))
    assert r_to.status == TranslationProviderStatus.UNAVAILABLE
    assert r_to.confirmed is False
    assert r_to.uncertainty_reason == "grounding_verifier_timeout"

    # 3. Exception -> fails closed.
    err_service = SignToTextTranslationService(
        cv_boundary=CVBoundaryService(acceptance_threshold=0.75),
        session_store=store,
        evidence_registry=registry,
        nlp_provider=provider,
        grounding_verifier=_TestFixtureGroundingVerifier(raise_exception=RuntimeError("boom")),
        allow_test_fixtures=True,
    )
    r_err = await err_service.translate_sign_to_text(_req("req_g_err"))
    assert r_err.status == TranslationProviderStatus.UNAVAILABLE
    assert r_err.confirmed is False
    assert r_err.uncertainty_reason == "grounding_verifier_error"

    # 4. grounded=False -> fails closed.
    false_service = SignToTextTranslationService(
        cv_boundary=CVBoundaryService(acceptance_threshold=0.75),
        session_store=store,
        evidence_registry=registry,
        nlp_provider=provider,
        grounding_verifier=_TestFixtureGroundingVerifier(grounded=False, reason="contradiction"),
        allow_test_fixtures=True,
    )
    r_false = await false_service.translate_sign_to_text(_req("req_g_false"))
    assert r_false.status == TranslationProviderStatus.UNAVAILABLE
    assert r_false.confirmed is False

    # 5. grounded=True WITH unsupported_claims -> REJECTED!
    claims_service = SignToTextTranslationService(
        cv_boundary=CVBoundaryService(acceptance_threshold=0.75),
        session_store=store,
        evidence_registry=registry,
        nlp_provider=provider,
        grounding_verifier=_TestFixtureGroundingVerifier(
            grounded=True,
            unsupported_claims=["UNGROUNDED_ENTITY"],
        ),
        allow_test_fixtures=True,
    )
    r_claims = await claims_service.translate_sign_to_text(_req("req_g_claims"))
    assert r_claims.status == TranslationProviderStatus.UNAVAILABLE
    assert r_claims.confirmed is False
    assert r_claims.uncertainty_reason == "unsupported_claims_present"
    assert r_claims.unsupported_concept_ids == ["UNGROUNDED_ENTITY"]

    # 6. Test-only verifier fixture rejected when allow_test_fixtures=False.
    prod_mode_service = SignToTextTranslationService(
        cv_boundary=CVBoundaryService(acceptance_threshold=0.75),
        session_store=store,
        evidence_registry=registry,
        nlp_provider=provider,
        grounding_verifier=_TestFixtureGroundingVerifier(grounded=True, is_test_fixture=True),
        allow_test_fixtures=False,
    )
    r_prod_block = await prod_mode_service.translate_sign_to_text(_req("req_g_prod_block"))
    assert r_prod_block.status == TranslationProviderStatus.UNAVAILABLE
    assert r_prod_block.confirmed is False
    assert r_prod_block.uncertainty_reason == "grounding_verifier_test_fixture_forbidden"

    # Unverified outputs NEVER entered session context!
    sess_after = await store.get(session.session_id)
    assert sess_after.context_history == []


@pytest.mark.anyio
async def test_grounded_context_isolation_and_safe_secret_logging() -> None:
    store = InMemorySessionStore(clock=ManualClock())
    sess_a = await store.create(SessionCreateRequest())
    sess_b = await store.create(SessionCreateRequest())
    registry = InMemoryEvidenceRegistry([_make_evidence_entry()], allow_test_fixtures=True)
    provider = _TestFixtureProvider(result_text="مثال تجريبي مصري")
    verifier = _TestFixtureGroundingVerifier(grounded=True)

    service = SignToTextTranslationService(
        cv_boundary=CVBoundaryService(acceptance_threshold=0.75),
        session_store=store,
        evidence_registry=registry,
        nlp_provider=provider,
        grounding_verifier=verifier,
        allow_test_fixtures=True,
    )

    resp_a = await service.translate_sign_to_text(
        TranslationRequest(
            request_id="req_a1",
            session_id=sess_a.session_id,
            direction=TranslationDirection.SIGN_TO_SPEECH,
            language_pair=LanguagePair(),
            cv_prediction=_make_cv_event(request_id="req_a1", session_id=sess_a.session_id),
        )
    )
    assert resp_a.status == TranslationProviderStatus.TRANSLATED
    assert resp_a.confirmed is True

    resp_b = await service.translate_sign_to_text(
        TranslationRequest(
            request_id="req_b1",
            session_id=sess_b.session_id,
            direction=TranslationDirection.SIGN_TO_SPEECH,
            language_pair=LanguagePair(),
            cv_prediction=_make_cv_event(request_id="req_b1", session_id=sess_b.session_id),
        )
    )
    assert resp_b.status == TranslationProviderStatus.TRANSLATED
    assert provider.seen_requests[1].context_history == []

    # Provider exception containing a synthetic secret must NOT appear in logs.
    # Capture directly on signova.backend so logger.propagate=False never drops records.
    synthetic_secret = "sk-synthetic_provider_secret_999999"
    failing_provider = _TestFixtureProvider(
        raise_exception=RuntimeError(f"auth failed for {synthetic_secret}")
    )
    fail_service = SignToTextTranslationService(
        cv_boundary=CVBoundaryService(acceptance_threshold=0.75),
        session_store=store,
        evidence_registry=registry,
        nlp_provider=failing_provider,
        grounding_verifier=verifier,
        allow_test_fixtures=True,
    )
    target_logger = logging.getLogger("signova.backend")
    log_stream = io.StringIO()
    capture_handler = logging.StreamHandler(log_stream)
    capture_handler.setLevel(logging.ERROR)
    capture_handler.setFormatter(JsonFormatter(include_tracebacks=False))
    previous_level = target_logger.level
    target_logger.setLevel(logging.ERROR)
    target_logger.addHandler(capture_handler)
    try:
        fail_resp = await fail_service.translate_sign_to_text(
            TranslationRequest(
                request_id="req_fail_sec",
                session_id=sess_a.session_id,
                direction=TranslationDirection.SIGN_TO_SPEECH,
                language_pair=LanguagePair(),
                cv_prediction=_make_cv_event(
                    request_id="req_fail_sec", session_id=sess_a.session_id
                ),
            )
        )
    finally:
        target_logger.removeHandler(capture_handler)
        target_logger.setLevel(previous_level)

    assert fail_resp.status == TranslationProviderStatus.UNAVAILABLE
    lines = [line for line in log_stream.getvalue().splitlines() if line.strip()]
    assert len(lines) >= 1
    parsed_logs = [json.loads(line) for line in lines]
    assert all(synthetic_secret not in line for line in lines)
    assert any(
        entry.get("exception_type") == "RuntimeError"
        and entry.get("provider_id") == "test_fixture_provider"
        and entry.get("error_category") == "provider_error"
        for entry in parsed_logs
    )


def test_validator_code_switching_proper_nouns_and_digits() -> None:
    validator = TranslationOutputValidator()
    evidence_ar = [
        _make_evidence_entry(
            concept_id="C_MEET",
            spoken_language=SpokenLanguage.AR_EG,
            meaning_text="عندي اجتماع الساعة 5",
        )
    ]
    evidence_en = [
        _make_evidence_entry(
            sign_language=SignLanguage.ASL,
            concept_id="C_VISIT",
            spoken_language=SpokenLanguage.EN,
            meaning_text="I am visiting Cairo",
            dialect="american",
        )
    ]

    def _res(text: str | None, *, concepts: list[str] | None = None) -> NLPProviderResult:
        return NLPProviderResult(
            provider_name="fixture",
            model_version="0.0.0",
            status=NLPGenerationStatus.TRANSLATED,
            generated_text=text,
            supported_concept_ids=concepts if concepts is not None else ["C_MEET"],
        )

    assert (
        validator.validate(
            _res("أنا رايح الـ meeting النهارده"),
            semantic_evidence=evidence_ar,
            target_spoken_language=SpokenLanguage.AR_EG,
        ).valid
        is True
    )
    assert (
        validator.validate(
            _res("This is an unrelated English sentence wrongly labeled as Egyptian Arabic ا"),
            semantic_evidence=evidence_ar,
            target_spoken_language=SpokenLanguage.AR_EG,
        ).valid
        is False
    )
    assert (
        validator.validate(
            _res("I am visiting خان الخليلي tomorrow", concepts=["C_VISIT"]),
            semantic_evidence=evidence_en,
            target_spoken_language=SpokenLanguage.EN,
        ).valid
        is True
    )
    assert (
        validator.validate(
            _res("عندي اجتماع الساعة ٥"),
            semantic_evidence=evidence_ar,
            target_spoken_language=SpokenLanguage.AR_EG,
        ).valid
        is True
    )
    assert (
        validator.validate(
            _res("عندي اجتماع الساعة 99"),
            semantic_evidence=evidence_ar,
            target_spoken_language=SpokenLanguage.AR_EG,
        ).valid
        is False
    )


def test_evaluation_policy_gate_honest_metrics_and_percentiles() -> None:
    """Phases 3 & 4: Approved ReleaseThresholdPolicy, honest metrics, R-7 P95 for n=1,2,10,20."""
    # P95 percentile verification across n=1, 2, 10, 20.
    assert compute_linear_percentile([10.0], 0.95) == 10.0
    assert compute_linear_percentile([10.0, 20.0], 0.95) == pytest.approx(19.5)
    assert compute_linear_percentile([float(i) for i in range(1, 11)], 0.95) == pytest.approx(9.55)
    assert compute_linear_percentile([float(i) for i in range(1, 21)], 0.95) == pytest.approx(19.05)

    assert sequence_token_f1("البيت رايح أنا", "أنا رايح البيت") < 0.5
    with pytest.raises(ValueError, match="empty list"):
        aggregate_benchmark_results([], dataset_id="empty", dataset_version="0.0.0")

    # Provider-reported concepts alone do NOT populate actual_hallucination_rate.
    sample_unverified = EvaluationSample(
        sample_id="s1",
        language_pair=LanguagePair(),
        expected_text="مثال تجريبي مصري",
        expected_concept_ids=["C1"],
        fixture_dialect_markers=["مصري"],
    )
    tr_resp = TranslationResponse(
        request_id="r1",
        session_id="s1",
        direction=TranslationDirection.SIGN_TO_SPEECH,
        language_pair=LanguagePair(),
        status=TranslationProviderStatus.TRANSLATED,
        confirmed=True,
        translated_text="مثال تجريبي مصري",
    )
    eval_res = evaluate_sample_response(
        sample_unverified,
        tr_resp,
        reported_concept_ids=["C1", "C_EXTRA_META"],
        latency_ms=5.0,
    )
    assert eval_res.metadata_unsupported_concept_detected is True
    assert eval_res.verified_hallucination_detected is None

    summary = aggregate_benchmark_results(
        [eval_res],
        dataset_id="fixture",
        dataset_version="0.0.0",
        dataset_status=EvaluationDatasetStatus.FIXTURE_ONLY,
    )
    assert summary.metadata_unsupported_concept_rate == 1.0
    assert summary.verified_hallucination_sample_count == 0
    assert summary.hallucination_annotation_coverage == 0.0
    assert summary.actual_hallucination_rate is None
    assert summary.false_acceptance_rate is None
    assert summary.egyptian_dialect_fidelity is None

    # ReleaseThresholdPolicy requires lead + domain approval and complete thresholds.
    with pytest.raises(ValidationError, match="technical lead"):
        ReleaseThresholdPolicy(
            policy_id="pol_1",
            policy_version="1.0.0",
            approval_status="approved",
            approved_by_technical_lead=False,
            approved_by_domain_expert=True,
        )

    approved_policy = ReleaseThresholdPolicy(
        policy_id="pol_1",
        policy_version="1.0.0",
        approval_status="approved",
        approved_by_technical_lead=True,
        approved_by_domain_expert=True,
        technical_lead_approver_id="tech_lead_1",
        domain_expert_approver_id="domain_expert_1",
        approved_at=datetime.now(UTC),
        approval_record_uri="docs/approvals/policy_v1.md",
        min_evaluation_sample_count=10,
        min_hallucination_annotation_coverage=0.80,
        min_exact_match_rate=0.80,
        min_mean_token_f1=0.85,
        max_actual_hallucination_rate=0.02,
        min_abstention_recall=0.90,
        min_human_adequacy_score=0.85,
        min_inter_annotator_agreement=0.70,
        min_areg_reviewers=2,
        min_esl_reviewers=2,
        max_p95_latency_ms=500.0,
    )

    # Zero-score review (human_adequacy_score=0.0, IAA=-1.0) MUST be blocked!
    bad_review = HumanEvaluationSignOff(
        native_areg_reviewers_approved=True,
        native_esl_reviewers_approved=True,
        areg_reviewer_ids=["rev_ar_1", "rev_ar_2"],
        esl_reviewer_ids=["rev_esl_1", "rev_esl_2"],
        human_adequacy_score=0.0,
        egyptian_dialect_adequacy=0.0,
        inter_annotator_agreement=-1.0,
        dataset_provenance_verified=True,
        split_isolation_verified=True,
        provenance_record_uri="docs/provenance.md",
        split_audit_record_uri="docs/splits.md",
        signed_off_at=datetime.now(UTC),
    )
    with pytest.raises(ValidationError, match="below approved policy threshold"):
        BenchmarkSummary(
            dataset_id="val_ds",
            dataset_version="1.0.0",
            dataset_status=EvaluationDatasetStatus.VALIDATED_DATASET,
            claims_production_readiness=True,
            release_policy=approved_policy,
            sample_count=10,
            verified_hallucination_sample_count=10,
            hallucination_annotation_coverage=1.0,
            exact_match_rate=0.9,
            mean_token_f1=0.9,
            metadata_unsupported_concept_rate=0.0,
            actual_hallucination_rate=0.0,
            abstention_rate=0.1,
            abstention_recall=0.95,
            false_acceptance_rate=0.05,
            p50_latency_ms=10.0,
            p95_latency_ms=20.0,
            human_evaluation=bad_review,
            evaluated_at=datetime.now(UTC),
        )

    # Without an approved policy, readiness stays blocked even with high scores.
    good_review = bad_review.model_copy(
        update={
            "human_adequacy_score": 0.92,
            "egyptian_dialect_adequacy": 0.90,
            "inter_annotator_agreement": 0.81,
        }
    )
    with pytest.raises(ValidationError, match="approved ReleaseThresholdPolicy"):
        BenchmarkSummary(
            dataset_id="val_ds",
            dataset_version="1.0.0",
            dataset_status=EvaluationDatasetStatus.VALIDATED_DATASET,
            claims_production_readiness=True,
            release_policy=ReleaseThresholdPolicy(policy_id="draft", policy_version="0.1.0"),
            sample_count=10,
            verified_hallucination_sample_count=10,
            hallucination_annotation_coverage=1.0,
            exact_match_rate=0.9,
            mean_token_f1=0.9,
            metadata_unsupported_concept_rate=0.0,
            actual_hallucination_rate=0.0,
            abstention_rate=0.1,
            abstention_recall=0.95,
            false_acceptance_rate=0.05,
            p50_latency_ms=10.0,
            p95_latency_ms=20.0,
            human_evaluation=good_review,
            evaluated_at=datetime.now(UTC),
        )

    # Approved policy + all thresholds met + auditable sign-off passes.
    passing = BenchmarkSummary(
        dataset_id="val_ds",
        dataset_version="1.0.0",
        dataset_status=EvaluationDatasetStatus.VALIDATED_DATASET,
        claims_production_readiness=True,
        release_policy=approved_policy,
        sample_count=10,
        verified_hallucination_sample_count=10,
        hallucination_annotation_coverage=1.0,
        exact_match_rate=0.9,
        mean_token_f1=0.9,
        metadata_unsupported_concept_rate=0.0,
        actual_hallucination_rate=0.0,
        egyptian_dialect_fidelity=0.90,
        abstention_rate=0.1,
        abstention_recall=0.95,
        false_acceptance_rate=0.05,
        p50_latency_ms=10.0,
        p95_latency_ms=20.0,
        human_evaluation=good_review,
        evaluated_at=datetime.now(UTC),
    )
    assert passing.claims_production_readiness is True


@pytest.mark.anyio
async def test_wrong_direction_raises_422_error() -> None:
    store = InMemorySessionStore(clock=ManualClock())
    session = await store.create(SessionCreateRequest())
    service = SignToTextTranslationService(
        cv_boundary=CVBoundaryService(),
        session_store=store,
        evidence_registry=InMemoryEvidenceRegistry(),
        nlp_provider=NotConfiguredNLPProvider(),
    )
    with pytest.raises(InvalidTranslationDirectionError):
        await service.translate_sign_to_text(
            TranslationRequest(
                request_id="req_dir",
                session_id=session.session_id,
                direction=TranslationDirection.SPEECH_TO_SIGN,
                language_pair=LanguagePair(),
                source_text="أهلا",
            )
        )


def test_empty_and_malformed_gloss_sequences() -> None:
    """Task 1.9: Empty and malformed gloss sequences normalize cleanly without invention."""
    normalizer = GlossNormalizer()
    empty_res = normalizer.normalize_sequence([], sign_language=SignLanguage.ESL)
    assert empty_res.is_empty is True
    assert empty_res.tokens == []

    malformed_res = normalizer.normalize_sequence(
        [GlossPrediction(gloss="\u200b---", confidence=0.8)],
        sign_language=SignLanguage.ESL,
    )
    assert malformed_res.is_empty is True
    assert malformed_res.malformed_tokens == ["\u200b---"]


@pytest.mark.anyio
async def test_unverified_rejected_uncertain_never_reach_nlp_provider() -> None:
    """Tasks 1.1, 1.2, 1.3: Unverified evidence and rejected/uncertain CV never reach NLP."""
    store = InMemorySessionStore(clock=ManualClock())
    session = await store.create(SessionCreateRequest())
    provider = _TestFixtureProvider()
    verifier = _TestFixtureGroundingVerifier(grounded=True)
    registry = InMemoryEvidenceRegistry(
        [
            _make_evidence_entry(
                normalized_gloss="UNVERIFIED_TOKEN",
                verification_state=VerificationState.UNVERIFIED,
            )
        ],
        allow_test_fixtures=True,
    )
    service = SignToTextTranslationService(
        cv_boundary=CVBoundaryService(acceptance_threshold=0.75),
        session_store=store,
        evidence_registry=registry,
        nlp_provider=provider,
        grounding_verifier=verifier,
        allow_test_fixtures=True,
    )

    unknown_resp = await service.translate_sign_to_text(
        TranslationRequest(
            request_id="req_unk",
            session_id=session.session_id,
            direction=TranslationDirection.SIGN_TO_SPEECH,
            language_pair=LanguagePair(),
            cv_prediction=_make_cv_event(
                request_id="req_unk",
                session_id=session.session_id,
                glosses=[{"gloss": "UNKNOWN_GLOSS", "confidence": 0.95}],
            ),
        )
    )
    assert unknown_resp.status == TranslationProviderStatus.UNAVAILABLE
    assert unknown_resp.missing_tokens == ["UNKNOWN_GLOSS"]

    unverified_resp = await service.translate_sign_to_text(
        TranslationRequest(
            request_id="req_unv",
            session_id=session.session_id,
            direction=TranslationDirection.SIGN_TO_SPEECH,
            language_pair=LanguagePair(),
            cv_prediction=_make_cv_event(
                request_id="req_unv",
                session_id=session.session_id,
                glosses=[{"gloss": "UNVERIFIED_TOKEN", "confidence": 0.95}],
            ),
        )
    )
    assert unverified_resp.status == TranslationProviderStatus.UNAVAILABLE
    assert unverified_resp.missing_tokens == ["UNVERIFIED_TOKEN"]

    rejected_resp = await service.translate_sign_to_text(
        TranslationRequest(
            request_id="req_rej",
            session_id=session.session_id,
            direction=TranslationDirection.SIGN_TO_SPEECH,
            language_pair=LanguagePair(),
            cv_prediction=_make_cv_event(
                request_id="req_rej",
                session_id=session.session_id,
                status="rejected",
                confidence=0.0,
                glosses=[],
                rejection_reason="no_hand",
                quality_flags=["NO_HAND_DETECTED"],
            ),
        )
    )
    assert rejected_resp.status == TranslationProviderStatus.UNINTERPRETABLE

    uncertain_resp = await service.translate_sign_to_text(
        TranslationRequest(
            request_id="req_unc",
            session_id=session.session_id,
            direction=TranslationDirection.SIGN_TO_SPEECH,
            language_pair=LanguagePair(),
            cv_prediction=_make_cv_event(
                request_id="req_unc",
                session_id=session.session_id,
                status="accepted",
                calibration_status="uncalibrated",
                confidence=0.95,
            ),
        )
    )
    assert uncertain_resp.status == TranslationProviderStatus.NEEDS_CONFIRMATION
    assert uncertain_resp.requires_user_confirmation is True
    assert len(provider.seen_requests) == 0


@pytest.mark.anyio
async def test_nlp_provider_timeout_and_not_configured_with_verified_evidence() -> None:
    """Tasks 1.4 & 1.5: NLPProvider timeout -> UNAVAILABLE; NotConfigured -> NOT_CONFIGURED."""
    store = InMemorySessionStore(clock=ManualClock())
    session = await store.create(SessionCreateRequest())
    registry = InMemoryEvidenceRegistry([_make_evidence_entry()], allow_test_fixtures=True)
    verifier = _TestFixtureGroundingVerifier(grounded=True)

    # Task 1.4: NLPProvider timeout returns UNAVAILABLE safely.
    slow_service = SignToTextTranslationService(
        cv_boundary=CVBoundaryService(acceptance_threshold=0.75),
        session_store=store,
        evidence_registry=registry,
        nlp_provider=_TestFixtureProvider(delay_seconds=0.2, timeout_seconds=0.02),
        grounding_verifier=verifier,
        allow_test_fixtures=True,
    )
    timeout_resp = await slow_service.translate_sign_to_text(
        TranslationRequest(
            request_id="req_nlp_to",
            session_id=session.session_id,
            direction=TranslationDirection.SIGN_TO_SPEECH,
            language_pair=LanguagePair(),
            cv_prediction=_make_cv_event(request_id="req_nlp_to", session_id=session.session_id),
        )
    )
    assert timeout_resp.status == TranslationProviderStatus.UNAVAILABLE
    assert timeout_resp.confirmed is False
    assert timeout_resp.uncertainty_reason == "provider_timeout"

    # Task 1.5: NotConfiguredNLPProvider with valid verified evidence returns NOT_CONFIGURED.
    nc_provider = NotConfiguredNLPProvider()
    assert isinstance(nc_provider, NLPProvider)
    assert (await nc_provider.health()).status == ComponentStatus.NOT_CONFIGURED
    nc_service = SignToTextTranslationService(
        cv_boundary=CVBoundaryService(acceptance_threshold=0.75),
        session_store=store,
        evidence_registry=registry,
        nlp_provider=nc_provider,
        grounding_verifier=verifier,
        allow_test_fixtures=True,
    )
    nc_resp = await nc_service.translate_sign_to_text(
        TranslationRequest(
            request_id="req_nc_verified",
            session_id=session.session_id,
            direction=TranslationDirection.SIGN_TO_SPEECH,
            language_pair=LanguagePair(),
            cv_prediction=_make_cv_event(
                request_id="req_nc_verified", session_id=session.session_id
            ),
        )
    )
    assert nc_resp.status == TranslationProviderStatus.NOT_CONFIGURED
    assert nc_resp.confirmed is False
    assert nc_resp.translated_text is None
    assert nc_resp.uncertainty_reason == "nlp_provider_not_configured"


@pytest.mark.anyio
async def test_empty_generated_text_unsupported_concepts_and_context_digits() -> None:
    """Tasks 1.6 & 1.7: Empty text, unsupported concepts, and confirmed vs unconfirmed context."""
    store = InMemorySessionStore(clock=ManualClock())
    session = await store.create(SessionCreateRequest())
    registry = InMemoryEvidenceRegistry(
        [_make_evidence_entry(concept_id="CONCEPT_FIXTURE_1")],
        allow_test_fixtures=True,
    )
    verifier = _TestFixtureGroundingVerifier(grounded=True)

    # Task 1.6: Empty/whitespace/None generated text rejected.
    for empty_val in ("", "   ", None):
        empty_service = SignToTextTranslationService(
            cv_boundary=CVBoundaryService(acceptance_threshold=0.75),
            session_store=store,
            evidence_registry=registry,
            nlp_provider=_TestFixtureProvider(result_text=empty_val),
            grounding_verifier=verifier,
            allow_test_fixtures=True,
        )
        empty_resp = await empty_service.translate_sign_to_text(
            TranslationRequest(
                request_id="req_empty_txt",
                session_id=session.session_id,
                direction=TranslationDirection.SIGN_TO_SPEECH,
                language_pair=LanguagePair(),
                cv_prediction=_make_cv_event(
                    request_id="req_empty_txt", session_id=session.session_id
                ),
            )
        )
        assert empty_resp.status == TranslationProviderStatus.UNAVAILABLE
        assert empty_resp.confirmed is False
        assert empty_resp.uncertainty_reason == "empty_generated_text"

    # Unsupported concepts returned in unsupported_concept_ids, NOT missing_tokens.
    bad_concept_service = SignToTextTranslationService(
        cv_boundary=CVBoundaryService(acceptance_threshold=0.75),
        session_store=store,
        evidence_registry=registry,
        nlp_provider=_TestFixtureProvider(
            result_text="مثال تجريبي مصري",
            concept_ids=["CONCEPT_FIXTURE_1", "CONCEPT_INVENTED_999"],
        ),
        grounding_verifier=verifier,
        allow_test_fixtures=True,
    )
    bad_concept_resp = await bad_concept_service.translate_sign_to_text(
        TranslationRequest(
            request_id="req_bad_c",
            session_id=session.session_id,
            direction=TranslationDirection.SIGN_TO_SPEECH,
            language_pair=LanguagePair(),
            cv_prediction=_make_cv_event(request_id="req_bad_c", session_id=session.session_id),
        )
    )
    assert bad_concept_resp.status == TranslationProviderStatus.UNAVAILABLE
    assert bad_concept_resp.missing_tokens == []
    assert bad_concept_resp.unsupported_concept_ids == ["CONCEPT_INVENTED_999"]
    assert bad_concept_resp.uncertainty_reason == "unsupported_concept_detected"

    # Task 1.7: Context-history numeric grounding (confirmed vs unconfirmed).
    validator = TranslationOutputValidator()
    evidence = [_make_evidence_entry(concept_id="C1", meaning_text="عندي اجتماع")]
    res_with_num = NLPProviderResult(
        provider_name="fixture",
        model_version="0.0.0",
        status=NLPGenerationStatus.TRANSLATED,
        generated_text="الميعاد الساعة ٣",
        supported_concept_ids=["C1"],
    )
    confirmed_turn = ContextTurn(
        request_id="ctx_conf",
        direction=TranslationDirection.SIGN_TO_SPEECH,
        sign_language="ESL",
        spoken_language="ar-EG",
        glosses=["SIGN_A"],
        text="الساعة 3",
        confirmed=True,
        timestamp=datetime(2026, 12, 6, 12, 0, tzinfo=UTC),
    )
    unconfirmed_turn = confirmed_turn.model_copy(update={"confirmed": False})
    assert (
        validator.validate(
            res_with_num,
            semantic_evidence=evidence,
            target_spoken_language=SpokenLanguage.AR_EG,
            context_history=[confirmed_turn],
        ).valid
        is True
    )
    unconf_verdict = validator.validate(
        res_with_num,
        semantic_evidence=evidence,
        target_spoken_language=SpokenLanguage.AR_EG,
        context_history=[unconfirmed_turn],
    )
    assert unconf_verdict.valid is False
    assert unconf_verdict.rejection_reason == "unsupported_numeric_hallucination"


def test_abstention_precision_recall_and_false_acceptance_distinction() -> None:
    """Tasks 1.8 & 2: Abstention metrics tested; false acceptance != verified hallucination."""
    sample_should_abstain = EvaluationSample(
        sample_id="s_abs_1",
        language_pair=LanguagePair(),
        expect_abstention=True,
    )
    sample_should_abstain_2 = EvaluationSample(
        sample_id="s_abs_2",
        language_pair=LanguagePair(),
        expect_abstention=True,
    )
    sample_answerable = EvaluationSample(
        sample_id="s_ans_1",
        language_pair=LanguagePair(),
        expected_text="مثال مصري",
        expected_concept_ids=["C1"],
        expect_abstention=False,
    )

    abstained_resp = TranslationResponse(
        request_id="r1",
        session_id="s1",
        direction=TranslationDirection.SIGN_TO_SPEECH,
        language_pair=LanguagePair(),
        status=TranslationProviderStatus.UNAVAILABLE,
        confirmed=False,
    )
    # False acceptance: expect_abstention=True but model returned TRANSLATED, with no human/NLI label.
    false_accept_resp = TranslationResponse(
        request_id="r2",
        session_id="s1",
        direction=TranslationDirection.SIGN_TO_SPEECH,
        language_pair=LanguagePair(),
        status=TranslationProviderStatus.TRANSLATED,
        confirmed=True,
        translated_text="مثال مصري",
    )

    ev_true_abs = evaluate_sample_response(
        sample_should_abstain, abstained_resp, reported_concept_ids=[], latency_ms=2.0
    )
    ev_false_acc = evaluate_sample_response(
        sample_should_abstain_2,
        false_accept_resp,
        reported_concept_ids=["C1"],
        latency_ms=2.0,
    )
    ev_false_abs = evaluate_sample_response(
        sample_answerable, abstained_resp, reported_concept_ids=[], latency_ms=2.0
    )

    # Task 2: False acceptance must NOT automatically set verified_hallucination_detected.
    assert ev_false_acc.abstained is False
    assert ev_false_acc.abstention_appropriate is False
    assert ev_false_acc.verified_hallucination_detected is None

    summary = aggregate_benchmark_results(
        [ev_true_abs, ev_false_acc, ev_false_abs],
        dataset_id="abstention_fixture",
        dataset_version="0.0.0",
    )
    # 2 abstained out of 3 (ev_true_abs was expected, ev_false_abs was not) -> precision = 0.5
    # 1 expected abstention caught out of 2 -> recall = 0.5
    # 1 false acceptance among 2 expected-abstention samples -> false_acceptance_rate = 0.5
    # actual_hallucination_rate remains None (no human or NLI annotation provided)!
    assert summary.abstention_rate == pytest.approx(2 / 3)
    assert summary.abstention_precision == pytest.approx(0.5)
    assert summary.abstention_recall == pytest.approx(0.5)
    assert summary.false_acceptance_rate == pytest.approx(0.5)
    assert summary.verified_hallucination_sample_count == 0
    assert summary.hallucination_annotation_coverage == 0.0
    assert summary.actual_hallucination_rate is None

    # When there are no expected-abstention samples, false_acceptance_rate and abstention_recall are None.
    no_expected_abs_summary = aggregate_benchmark_results(
        [ev_false_abs],
        dataset_id="no_exp_abs_fixture",
        dataset_version="0.0.0",
    )
    assert no_expected_abs_summary.abstention_recall is None
    assert no_expected_abs_summary.false_acceptance_rate is None


def test_vacuous_thresholds_and_missing_policy_approvals_rejected() -> None:
    """Task 3: Vacuous thresholds & incomplete policy/reviewer metadata must be rejected."""
    base_kwargs: dict[str, object] = {
        "policy_id": "pol_adv",
        "policy_version": "1.0.0",
        "approval_status": "approved",
        "approved_by_technical_lead": True,
        "approved_by_domain_expert": True,
        "technical_lead_approver_id": "lead_id",
        "domain_expert_approver_id": "domain_id",
        "approved_at": datetime.now(UTC),
        "approval_record_uri": "docs/approvals/pol.md",
        "min_evaluation_sample_count": 50,
        "min_hallucination_annotation_coverage": 0.8,
        "min_exact_match_rate": 0.5,
        "min_mean_token_f1": 0.5,
        "max_actual_hallucination_rate": 0.1,
        "min_abstention_recall": 0.5,
        "min_human_adequacy_score": 0.5,
        "min_inter_annotator_agreement": 0.5,
        "max_p95_latency_ms": 500.0,
    }

    # Vacuous thresholds must be rejected.
    for field_name, bad_val in (
        ("min_evaluation_sample_count", 1),
        ("min_hallucination_annotation_coverage", 0.0),
        ("min_exact_match_rate", 0.0),
        ("min_mean_token_f1", 0.0),
        ("min_abstention_recall", 0.0),
        ("min_human_adequacy_score", 0.0),
        ("min_inter_annotator_agreement", -1.0),
        ("min_inter_annotator_agreement", 0.0),
        ("max_actual_hallucination_rate", 1.0),
    ):
        with pytest.raises(ValidationError):
            ReleaseThresholdPolicy(**{**base_kwargs, field_name: bad_val})

    # Missing auditable approval metadata or required coverage/sample thresholds must be rejected.
    for missing_field in (
        "technical_lead_approver_id",
        "domain_expert_approver_id",
        "approved_at",
        "approval_record_uri",
        "min_evaluation_sample_count",
        "min_hallucination_annotation_coverage",
    ):
        with pytest.raises(ValidationError):
            ReleaseThresholdPolicy(**{**base_kwargs, missing_field: None})

    # Blank reviewer identifiers in HumanEvaluationSignOff must be rejected.
    with pytest.raises(ValidationError, match="areg_reviewer_ids"):
        HumanEvaluationSignOff(areg_reviewer_ids=["rev_1", "   "])
    with pytest.raises(ValidationError, match="esl_reviewer_ids"):
        HumanEvaluationSignOff(esl_reviewer_ids=[""])


def _make_approved_policy(**overrides: object) -> ReleaseThresholdPolicy:
    kwargs: dict[str, object] = {
        "policy_id": "pol_gate_test",
        "policy_version": "1.0.0",
        "approval_status": "approved",
        "approved_by_technical_lead": True,
        "approved_by_domain_expert": True,
        "technical_lead_approver_id": "lead_reviewer",
        "domain_expert_approver_id": "domain_reviewer",
        "approved_at": datetime.now(UTC),
        "approval_record_uri": "docs/approvals/gate_test.md",
        "min_evaluation_sample_count": 10,
        "min_hallucination_annotation_coverage": 0.80,
        "min_exact_match_rate": 0.70,
        "min_mean_token_f1": 0.75,
        "max_actual_hallucination_rate": 0.05,
        "min_abstention_recall": 0.80,
        "min_human_adequacy_score": 0.80,
        "min_inter_annotator_agreement": 0.65,
        "min_areg_reviewers": 2,
        "min_esl_reviewers": 2,
        "max_p95_latency_ms": 500.0,
    }
    kwargs.update(overrides)
    return ReleaseThresholdPolicy(**kwargs)


def _make_valid_human_signoff(**overrides: object) -> HumanEvaluationSignOff:
    kwargs: dict[str, object] = {
        "native_areg_reviewers_approved": True,
        "native_esl_reviewers_approved": True,
        "areg_reviewer_ids": ["areg_1", "areg_2"],
        "esl_reviewer_ids": ["esl_1", "esl_2"],
        "human_adequacy_score": 0.90,
        "egyptian_dialect_adequacy": 0.90,
        "inter_annotator_agreement": 0.80,
        "dataset_provenance_verified": True,
        "split_isolation_verified": True,
        "provenance_record_uri": "docs/provenance_v1.md",
        "split_audit_record_uri": "docs/split_audit_v1.md",
        "signed_off_at": datetime.now(UTC),
    }
    kwargs.update(overrides)
    return HumanEvaluationSignOff(**kwargs)


def test_non_finite_and_out_of_range_confidence_and_latency_rejected() -> None:
    """Step 07.4.2 Tasks 1 & 4: NaN, +/-inf, out-of-range, and bool values never bypass."""
    nan = float("nan")
    pos_inf = float("inf")
    neg_inf = float("-inf")

    # Critical end-to-end adversarial test: full production-readiness payload using NaN MUST fail.
    with pytest.raises(ValidationError):
        nan_policy = _make_approved_policy(
            min_exact_match_rate=nan,
            min_mean_token_f1=nan,
            max_actual_hallucination_rate=nan,
            min_abstention_recall=nan,
            min_human_adequacy_score=nan,
            min_hallucination_annotation_coverage=nan,
            min_inter_annotator_agreement=nan,
            max_p95_latency_ms=nan,
        )
        nan_signoff = _make_valid_human_signoff(
            human_adequacy_score=nan,
            egyptian_dialect_adequacy=nan,
            inter_annotator_agreement=nan,
        )
        BenchmarkSummary(
            dataset_id="nan_ds",
            dataset_version="1.0.0",
            dataset_status=EvaluationDatasetStatus.VALIDATED_DATASET,
            claims_production_readiness=True,
            release_policy=nan_policy,
            sample_count=10,
            verified_hallucination_sample_count=10,
            hallucination_annotation_coverage=nan,
            exact_match_rate=nan,
            mean_token_f1=nan,
            metadata_unsupported_concept_rate=nan,
            actual_hallucination_rate=nan,
            abstention_rate=nan,
            abstention_recall=nan,
            false_acceptance_rate=nan,
            p50_latency_ms=nan,
            p95_latency_ms=nan,
            human_evaluation=nan_signoff,
            evaluated_at=datetime.now(UTC),
        )

    # ReleaseThresholdPolicy fields reject NaN, +/-inf, out-of-range, and booleans.
    for field_name in (
        "min_exact_match_rate",
        "min_mean_token_f1",
        "max_actual_hallucination_rate",
        "min_abstention_recall",
        "min_human_adequacy_score",
        "min_hallucination_annotation_coverage",
    ):
        for bad_val in (nan, pos_inf, neg_inf, -0.01, 1.01, True, False):
            with pytest.raises(ValidationError):
                ReleaseThresholdPolicy(policy_id="p", policy_version="1", **{field_name: bad_val})

    for bad_iaa in (nan, pos_inf, neg_inf, -1.01, 1.01, True, False):
        with pytest.raises(ValidationError):
            ReleaseThresholdPolicy(
                policy_id="p", policy_version="1", min_inter_annotator_agreement=bad_iaa
            )

    for bad_lat in (nan, pos_inf, neg_inf, 0.0, -5.0, True, False):
        with pytest.raises(ValidationError):
            ReleaseThresholdPolicy(policy_id="p", policy_version="1", max_p95_latency_ms=bad_lat)

    with pytest.raises(ValidationError):
        ReleaseThresholdPolicy(policy_id="p", policy_version="1", min_evaluation_sample_count=True)

    # HumanEvaluationSignOff fields reject NaN, +/-inf, out-of-range, and booleans.
    for field_name in ("human_adequacy_score", "egyptian_dialect_adequacy"):
        for bad_val in (nan, pos_inf, neg_inf, -0.1, 1.1, True, False):
            with pytest.raises(ValidationError):
                HumanEvaluationSignOff(**{field_name: bad_val})
    for bad_iaa in (nan, pos_inf, neg_inf, -1.1, 1.1, True, False):
        with pytest.raises(ValidationError):
            HumanEvaluationSignOff(inter_annotator_agreement=bad_iaa)

    # SampleEvaluationResult fields reject NaN, +/-inf, out-of-range, negative/non-finite latency, bools.
    base_sample = {
        "sample_id": "s1",
        "metadata_unsupported_concept_detected": False,
        "abstained": False,
        "expected_abstention": False,
        "abstention_appropriate": True,
        "latency_ms": 5.0,
    }
    for field_name in (
        "token_f1",
        "reported_concept_recall",
        "reported_concept_precision",
        "unsupported_reported_concept_rate",
        "fixture_dialect_marker_hit_rate",
    ):
        for bad_val in (nan, pos_inf, neg_inf, -0.05, 1.05, True, False):
            with pytest.raises(ValidationError):
                SampleEvaluationResult(**{**base_sample, field_name: bad_val})
    for bad_lat in (nan, pos_inf, neg_inf, -0.1, True, False):
        with pytest.raises(ValidationError):
            SampleEvaluationResult(**{**base_sample, "latency_ms": bad_lat})

    # BenchmarkSummary rejects NaN, +/-inf, out-of-range, negative/non-finite latency, and bools.
    base_summary = {
        "dataset_id": "ds",
        "dataset_version": "1.0.0",
        "sample_count": 10,
        "metadata_unsupported_concept_rate": 0.0,
        "abstention_rate": 0.1,
        "p50_latency_ms": 5.0,
        "p95_latency_ms": 10.0,
        "evaluated_at": datetime.now(UTC),
    }
    for field_name in (
        "hallucination_annotation_coverage",
        "exact_match_rate",
        "mean_token_f1",
        "mean_reported_concept_recall",
        "mean_reported_concept_precision",
        "unsupported_reported_concept_rate",
        "metadata_unsupported_concept_rate",
        "actual_hallucination_rate",
        "egyptian_dialect_fidelity",
        "abstention_rate",
        "abstention_precision",
        "abstention_recall",
        "false_acceptance_rate",
    ):
        for bad_val in (nan, pos_inf, neg_inf, -0.01, 1.01, True, False):
            with pytest.raises(ValidationError):
                BenchmarkSummary(**{**base_summary, field_name: bad_val})
    for bad_lat in (nan, pos_inf, neg_inf, -1.0, True, False):
        with pytest.raises(ValidationError):
            BenchmarkSummary(**{**base_summary, "p50_latency_ms": bad_lat})
        with pytest.raises(ValidationError):
            BenchmarkSummary(**{**base_summary, "p95_latency_ms": bad_lat})

    # Standalone latency helpers reject non-finite inputs too.
    with pytest.raises(ValueError):
        compute_linear_percentile([nan], 0.5)
    with pytest.raises(ValidationError):
        evaluate_sample_response(
            EvaluationSample(sample_id="s1", language_pair=LanguagePair(), expect_abstention=True),
            TranslationResponse(
                request_id="r1",
                session_id="sess1",
                direction=TranslationDirection.SIGN_TO_SPEECH,
                language_pair=LanguagePair(),
                status=TranslationProviderStatus.UNAVAILABLE,
                confirmed=False,
            ),
            reported_concept_ids=[],
            latency_ms=pos_inf,
        )


def test_sample_count_and_hallucination_coverage_production_gates() -> None:
    """Step 07.4.2 Tasks 3 & 4: Sample-count and hallucination-coverage gates cannot be bypassed."""
    approved_policy = _make_approved_policy(
        min_evaluation_sample_count=10,
        min_hallucination_annotation_coverage=0.80,
    )
    good_signoff = _make_valid_human_signoff()

    # 1. One sample cannot bypass min_evaluation_sample_count=10.
    with pytest.raises(ValidationError, match="min_evaluation_sample_count"):
        BenchmarkSummary(
            dataset_id="val_ds",
            dataset_version="1.0.0",
            dataset_status=EvaluationDatasetStatus.VALIDATED_DATASET,
            claims_production_readiness=True,
            release_policy=approved_policy,
            sample_count=1,
            verified_hallucination_sample_count=1,
            hallucination_annotation_coverage=1.0,
            exact_match_rate=1.0,
            mean_token_f1=1.0,
            metadata_unsupported_concept_rate=0.0,
            actual_hallucination_rate=0.0,
            abstention_rate=0.0,
            abstention_recall=1.0,
            false_acceptance_rate=0.0,
            p50_latency_ms=5.0,
            p95_latency_ms=10.0,
            human_evaluation=good_signoff,
            evaluated_at=datetime.now(UTC),
        )

    # 2. Missing annotation coverage (None) blocks production readiness.
    with pytest.raises(ValidationError, match="verified_hallucination_sample_count"):
        BenchmarkSummary(
            dataset_id="val_ds",
            dataset_version="1.0.0",
            dataset_status=EvaluationDatasetStatus.VALIDATED_DATASET,
            claims_production_readiness=True,
            release_policy=approved_policy,
            sample_count=10,
            verified_hallucination_sample_count=None,
            hallucination_annotation_coverage=None,
            exact_match_rate=0.9,
            mean_token_f1=0.9,
            metadata_unsupported_concept_rate=0.0,
            actual_hallucination_rate=None,
            abstention_rate=0.1,
            abstention_recall=0.95,
            false_acceptance_rate=0.05,
            p50_latency_ms=5.0,
            p95_latency_ms=10.0,
            human_evaluation=good_signoff,
            evaluated_at=datetime.now(UTC),
        )

    # 3. Incomplete annotation (4 of 10 verified -> coverage 0.4 < 0.8) cannot pass readiness,
    # and actual_hallucination_rate reflects ONLY the 4 verified samples (1/4 = 0.25, not 1/10).
    results: list[SampleEvaluationResult] = []
    for idx in range(10):
        verified_flag: bool | None = None
        if idx == 0:
            verified_flag = True
        elif idx in (1, 2, 3):
            verified_flag = False
        results.append(
            SampleEvaluationResult(
                sample_id=f"s_{idx}",
                exact_match=(idx != 9),
                token_f1=1.0 if idx != 9 else 0.0,
                reported_concept_recall=1.0,
                reported_concept_precision=1.0,
                unsupported_reported_concept_rate=0.0,
                metadata_unsupported_concept_detected=False,
                verified_hallucination_detected=verified_flag,
                abstained=(idx == 9),
                expected_abstention=(idx == 9),
                abstention_appropriate=True,
                latency_ms=10.0,
            )
        )

    partial_summary = aggregate_benchmark_results(
        results,
        dataset_id="val_ds",
        dataset_version="1.0.0",
        dataset_status=EvaluationDatasetStatus.VALIDATED_DATASET,
        claims_production_readiness=False,
        release_policy=approved_policy,
        human_evaluation=good_signoff,
    )
    assert partial_summary.sample_count == 10
    assert partial_summary.verified_hallucination_sample_count == 4
    assert partial_summary.hallucination_annotation_coverage == pytest.approx(0.4)
    assert partial_summary.actual_hallucination_rate == pytest.approx(0.25)

    with pytest.raises(ValidationError, match="hallucination_annotation_coverage"):
        aggregate_benchmark_results(
            results,
            dataset_id="val_ds",
            dataset_version="1.0.0",
            dataset_status=EvaluationDatasetStatus.VALIDATED_DATASET,
            claims_production_readiness=True,
            release_policy=approved_policy,
            human_evaluation=good_signoff,
        )

    # Even with 0 hallucinations among 4/10 verified samples, 0.4 < 0.8 coverage blocks readiness.
    with pytest.raises(ValidationError, match="hallucination_annotation_coverage"):
        BenchmarkSummary(
            dataset_id="val_ds",
            dataset_version="1.0.0",
            dataset_status=EvaluationDatasetStatus.VALIDATED_DATASET,
            claims_production_readiness=True,
            release_policy=approved_policy,
            sample_count=10,
            verified_hallucination_sample_count=4,
            hallucination_annotation_coverage=0.4,
            exact_match_rate=0.9,
            mean_token_f1=0.9,
            metadata_unsupported_concept_rate=0.0,
            actual_hallucination_rate=0.0,
            abstention_rate=0.1,
            abstention_recall=0.95,
            false_acceptance_rate=0.05,
            p50_latency_ms=5.0,
            p95_latency_ms=10.0,
            human_evaluation=good_signoff,
            evaluated_at=datetime.now(UTC),
        )

    # 4. Inconsistent verified count vs coverage/sample_count fabrication is rejected.
    with pytest.raises(
        ValidationError, match="hallucination_annotation_coverage must be present and equal"
    ):
        BenchmarkSummary(
            dataset_id="val_ds",
            dataset_version="1.0.0",
            sample_count=10,
            verified_hallucination_sample_count=2,
            hallucination_annotation_coverage=1.0,
            actual_hallucination_rate=0.0,
            metadata_unsupported_concept_rate=0.0,
            abstention_rate=0.0,
            p50_latency_ms=5.0,
            p95_latency_ms=10.0,
            evaluated_at=datetime.now(UTC),
        )
    with pytest.raises(ValidationError, match="cannot exceed sample_count"):
        BenchmarkSummary(
            dataset_id="val_ds",
            dataset_version="1.0.0",
            sample_count=10,
            verified_hallucination_sample_count=11,
            metadata_unsupported_concept_rate=0.0,
            abstention_rate=0.0,
            p50_latency_ms=5.0,
            p95_latency_ms=10.0,
            evaluated_at=datetime.now(UTC),
        )
    with pytest.raises(ValidationError, match="actual_hallucination_rate must be None"):
        BenchmarkSummary(
            dataset_id="val_ds",
            dataset_version="1.0.0",
            sample_count=10,
            verified_hallucination_sample_count=0,
            hallucination_annotation_coverage=0.0,
            actual_hallucination_rate=0.0,
            metadata_unsupported_concept_rate=0.0,
            abstention_rate=0.0,
            p50_latency_ms=5.0,
            p95_latency_ms=10.0,
            evaluated_at=datetime.now(UTC),
        )


def test_unique_sample_ids_enforced_in_aggregation() -> None:
    """Step 07.4.3 Tasks 1 & 4: Duplicate or empty sample IDs cannot inflate metrics."""

    def _res(
        sample_id: str,
        *,
        exact: bool = True,
        hallucinated: bool | None = False,
        abstained: bool = False,
    ) -> SampleEvaluationResult:
        return SampleEvaluationResult(
            sample_id=sample_id,
            exact_match=exact,
            token_f1=1.0 if exact else 0.0,
            reported_concept_recall=1.0,
            reported_concept_precision=1.0,
            unsupported_reported_concept_rate=0.0,
            metadata_unsupported_concept_detected=False,
            verified_hallucination_detected=hallucinated,
            abstained=abstained,
            expected_abstention=False,
            abstention_appropriate=not abstained,
            latency_ms=5.0,
        )

    # Empty and whitespace-only sample_ids are rejected on schemas and in aggregation.
    for bad_id in ("", "   ", "\t\n"):
        with pytest.raises(ValidationError, match="sample_id"):
            EvaluationSample(sample_id=bad_id, language_pair=LanguagePair())
        with pytest.raises(ValidationError, match="sample_id"):
            _res(bad_id)

    unvalidated = SampleEvaluationResult.model_construct(
        sample_id="   ",
        exact_match=True,
        token_f1=1.0,
        reported_concept_recall=1.0,
        reported_concept_precision=1.0,
        unsupported_reported_concept_rate=0.0,
        metadata_unsupported_concept_detected=False,
        verified_hallucination_detected=False,
        abstained=False,
        expected_abstention=False,
        abstention_appropriate=True,
        latency_ms=5.0,
    )
    with pytest.raises(ValueError, match="sample_id"):
        aggregate_benchmark_results([unvalidated], dataset_id="ds", dataset_version="1.0.0")

    # Whitespace-padded IDs normalize cleanly; duplicate after normalization is rejected.
    padded = _res("  unique_1  ")
    assert padded.sample_id == "unique_1"

    # Adversarial: 10 results with only 1 unique sample_id cannot inflate sample_count or readiness.
    approved_policy = _make_approved_policy(min_evaluation_sample_count=10)
    signoff = _make_valid_human_signoff()
    ten_duplicates = [_res("same_id") if i % 2 == 0 else _res(" same_id ") for i in range(10)]
    with pytest.raises(ValueError, match="Duplicate sample_id"):
        aggregate_benchmark_results(
            ten_duplicates,
            dataset_id="val_ds",
            dataset_version="1.0.0",
            dataset_status=EvaluationDatasetStatus.VALIDATED_DATASET,
            claims_production_readiness=True,
            release_policy=approved_policy,
            human_evaluation=signoff,
        )

    # Duplicate sample IDs with conflicting prediction outcomes must be rejected, not deduplicated.
    conflicting = [
        _res("s_conflict", exact=True, hallucinated=False, abstained=False),
        _res("s_conflict", exact=False, hallucinated=True, abstained=True),
    ]
    with pytest.raises(ValueError, match="Duplicate sample_id"):
        aggregate_benchmark_results(conflicting, dataset_id="ds", dataset_version="1.0.0")

    # Duplicating a verified sample cannot inflate annotation coverage or verified count.
    inflated_coverage = [
        _res("s_verified", hallucinated=False),
        _res("s_verified", hallucinated=False),
        _res("s_unverified", hallucinated=None),
    ]
    with pytest.raises(ValueError, match="Duplicate sample_id"):
        aggregate_benchmark_results(inflated_coverage, dataset_id="ds", dataset_version="1.0.0")


def test_strict_hallucination_coverage_consistency_rules() -> None:
    """Step 07.4.3 Tasks 2 & 4: All non-production and production coverage invariants hold."""
    base = {
        "dataset_id": "ds_cov",
        "dataset_version": "1.0.0",
        "claims_production_readiness": False,
        "sample_count": 10,
        "metadata_unsupported_concept_rate": 0.0,
        "abstention_rate": 0.0,
        "p50_latency_ms": 5.0,
        "p95_latency_ms": 10.0,
        "evaluated_at": datetime.now(UTC),
    }

    # Rule 1: verified is None -> coverage and actual_hallucination_rate must both be None.
    assert (
        BenchmarkSummary(
            **{
                **base,
                "verified_hallucination_sample_count": None,
                "hallucination_annotation_coverage": None,
                "actual_hallucination_rate": None,
            }
        ).hallucination_annotation_coverage
        is None
    )
    for bad_cov, bad_rate in ((0.0, None), (0.5, None), (None, 0.0), (1.0, 0.0)):
        with pytest.raises(ValidationError):
            BenchmarkSummary(
                **{
                    **base,
                    "verified_hallucination_sample_count": None,
                    "hallucination_annotation_coverage": bad_cov,
                    "actual_hallucination_rate": bad_rate,
                }
            )

    # Rule 2: verified == 0 -> coverage must equal 0.0 and actual_hallucination_rate must be None.
    zero_ok = BenchmarkSummary(
        **{
            **base,
            "verified_hallucination_sample_count": 0,
            "hallucination_annotation_coverage": 0.0,
            "actual_hallucination_rate": None,
        }
    )
    assert zero_ok.hallucination_annotation_coverage == 0.0
    assert zero_ok.actual_hallucination_rate is None
    for bad_cov, bad_rate in ((None, None), (0.1, None), (0.0, 0.0), (0.5, 0.0)):
        with pytest.raises(ValidationError):
            BenchmarkSummary(
                **{
                    **base,
                    "verified_hallucination_sample_count": 0,
                    "hallucination_annotation_coverage": bad_cov,
                    "actual_hallucination_rate": bad_rate,
                }
            )

    # Rule 3: verified > 0 -> coverage must match verified/sample_count AND rate must be present.
    partial_ok = BenchmarkSummary(
        **{
            **base,
            "verified_hallucination_sample_count": 4,
            "hallucination_annotation_coverage": 0.4,
            "actual_hallucination_rate": 0.25,
        }
    )
    assert partial_ok.hallucination_annotation_coverage == pytest.approx(0.4)
    for bad_cov, bad_rate in ((None, 0.25), (0.5, 0.25), (0.4, None), (None, None)):
        with pytest.raises(ValidationError):
            BenchmarkSummary(
                **{
                    **base,
                    "verified_hallucination_sample_count": 4,
                    "hallucination_annotation_coverage": bad_cov,
                    "actual_hallucination_rate": bad_rate,
                }
            )

    # Rule 4: verified > sample_count always rejected.
    with pytest.raises(ValidationError, match="cannot exceed sample_count"):
        BenchmarkSummary(
            **{
                **base,
                "verified_hallucination_sample_count": 11,
                "hallucination_annotation_coverage": 1.0,
                "actual_hallucination_rate": 0.0,
            }
        )


def test_independent_dual_approvers_required_on_policy() -> None:
    """Step 07.4.3 Tasks 3 & 4: Approver IDs are normalized, non-empty, and distinct."""
    policy = _make_approved_policy(
        technical_lead_approver_id="  lead_alice  ",
        domain_expert_approver_id="  domain_bob  ",
        approval_record_uri="  docs/approvals/gate_v2.md  ",
    )
    assert policy.technical_lead_approver_id == "lead_alice"
    assert policy.domain_expert_approver_id == "domain_bob"
    assert policy.approval_record_uri == "docs/approvals/gate_v2.md"

    # Empty or whitespace-only approver IDs or approval URI rejected.
    for blank in ("", "   ", "\t"):
        with pytest.raises(ValidationError, match="technical_lead_approver_id"):
            _make_approved_policy(technical_lead_approver_id=blank)
        with pytest.raises(ValidationError, match="domain_expert_approver_id"):
            _make_approved_policy(domain_expert_approver_id=blank)
        with pytest.raises(ValidationError, match="approval_record_uri"):
            _make_approved_policy(approval_record_uri=blank)

    # Identical, whitespace-padded, or case-folded same approver identity rejected.
    for lead_id, domain_id in (
        ("same_person", "same_person"),
        ("  same_person ", "same_person"),
        ("same_person", "SAME_PERSON"),
    ):
        with pytest.raises(ValidationError, match="distinct independent approvers"):
            _make_approved_policy(
                technical_lead_approver_id=lead_id,
                domain_expert_approver_id=domain_id,
            )


def test_canonical_reviewer_identity_and_readiness_enforcement() -> None:
    """Step 07.4.4 Tasks 1-3: Reviewer IDs normalize (NFC + strip) and deduplicate canonically."""
    # Distinct whitespace-padded and NFD-encoded reviewer IDs normalize to NFC + stripped and pass.
    valid_signoff = _make_valid_human_signoff(
        areg_reviewer_ids=["  \u0627\u0654\u062d\u0645\u062f  ", "  areg_second "],
        esl_reviewer_ids=["  Jose\u0301 ", "esl_second  "],
    )
    assert valid_signoff.areg_reviewer_ids == ["\u0623\u062d\u0645\u062f", "areg_second"]
    assert valid_signoff.esl_reviewer_ids == ["Jos\u00e9", "esl_second"]

    # Both AREG and ESL reject NFC/NFD equivalents, whitespace duplicates, case duplicates, and exact duplicates.
    duplicate_pairs = (
        ["Jos\u00e9", "Jose\u0301"],
        ["\u0623\u062d\u0645\u062f", "\u0627\u0654\u062d\u0645\u062f"],
        ["rev_alpha", "  rev_alpha  "],
        ["Reviewer_A", "reviewer_a"],
        ["rev_exact", "rev_exact"],
    )
    for dup_pair in duplicate_pairs:
        with pytest.raises(ValidationError, match="areg_reviewer_ids"):
            _make_valid_human_signoff(areg_reviewer_ids=dup_pair)
        with pytest.raises(ValidationError, match="esl_reviewer_ids"):
            _make_valid_human_signoff(esl_reviewer_ids=dup_pair)

    approved_policy = _make_approved_policy(
        min_evaluation_sample_count=10,
        min_hallucination_annotation_coverage=0.80,
        min_areg_reviewers=2,
        min_esl_reviewers=2,
    )
    base_readiness = {
        "dataset_id": "val_ds",
        "dataset_version": "1.0.0",
        "dataset_status": EvaluationDatasetStatus.VALIDATED_DATASET,
        "claims_production_readiness": True,
        "release_policy": approved_policy,
        "sample_count": 10,
        "verified_hallucination_sample_count": 10,
        "hallucination_annotation_coverage": 1.0,
        "exact_match_rate": 0.9,
        "mean_token_f1": 0.9,
        "metadata_unsupported_concept_rate": 0.0,
        "actual_hallucination_rate": 0.0,
        "abstention_rate": 0.1,
        "abstention_recall": 0.95,
        "false_acceptance_rate": 0.05,
        "p50_latency_ms": 5.0,
        "p95_latency_ms": 10.0,
        "evaluated_at": datetime.now(UTC),
    }

    # Fewer than min distinct reviewers fails production readiness.
    with pytest.raises(ValidationError, match="native Egyptian Arabic reviewer"):
        BenchmarkSummary(
            **{
                **base_readiness,
                "human_evaluation": _make_valid_human_signoff(areg_reviewer_ids=["only_one"]),
            }
        )
    with pytest.raises(ValidationError, match="native ESL reviewer"):
        BenchmarkSummary(
            **{
                **base_readiness,
                "human_evaluation": _make_valid_human_signoff(esl_reviewer_ids=["only_one"]),
            }
        )

    # Even if unvalidated construction injects NFC/NFD or case duplicates, readiness gate blocks them.
    bypass_areg = HumanEvaluationSignOff.model_construct(
        **{
            **valid_signoff.model_dump(),
            "areg_reviewer_ids": ["Jos\u00e9", "Jose\u0301"],
        }
    )
    with pytest.raises(ValidationError, match="native Egyptian Arabic reviewer"):
        BenchmarkSummary(**{**base_readiness, "human_evaluation": bypass_areg})

    bypass_esl = HumanEvaluationSignOff.model_construct(
        **{
            **valid_signoff.model_dump(),
            "esl_reviewer_ids": ["Reviewer_One", "reviewer_one"],
        }
    )
    with pytest.raises(ValidationError, match="native ESL reviewer"):
        BenchmarkSummary(**{**base_readiness, "human_evaluation": bypass_esl})

    # Distinct canonical AREG and ESL reviewers pass production readiness.
    passing = BenchmarkSummary(**{**base_readiness, "human_evaluation": valid_signoff})
    assert passing.claims_production_readiness is True
