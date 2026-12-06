"""Comprehensive tests for Sign-to-Text, Text-to-Sign, CV/Avatar/TTS contracts, & Context."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from backend.app.cv_boundary.validator import CVBoundaryService
from backend.app.errors import CVPayloadValidationError
from backend.app.nlp.avatar_tts import AvatarPayload, AvatarSignUnit, AvatarValidationStatus
from backend.app.nlp.context import SessionContextManager
from backend.app.nlp.cv_adapter import (
    CanonicalCVPredictionInput,
    adapt_karsl_research_candidate,
    reject_raw_tensor_payload,
)
from backend.app.nlp.evidence import (
    EvidenceProvenance,
    GlossEvidenceEntry,
    InMemoryEvidenceRegistry,
    LanguageMeaning,
    SemanticConcept,
    VerificationState,
)
from backend.app.nlp.gloss_processing import NonManualSignalMetadata
from backend.app.nlp.provider import NotConfiguredNLPProvider
from backend.app.nlp.sign_to_text import SignToTextNLPEngine, SignToTextNLPRequest
from backend.app.nlp.text_to_sign import (
    GrammarOrderingRule,
    TextToSignRequest,
    TextToSignTranslationEngine,
)
from backend.app.nlp.tracks import SpokenOutputStyle
from backend.app.nlp.validator import (
    AvatarPayloadValidator,
    GroundingVerdict,
    NLPResultStatus,
)
from backend.app.schemas.common import (
    LanguagePair,
    SignLanguage,
    SpokenLanguage,
    TranslationDirection,
)
from backend.app.schemas.cv import CalibrationStatus, GlossPrediction, PredictionStatus
from backend.app.schemas.session import ContextTurn, SessionCreateRequest
from backend.app.schemas.system import ComponentReadiness, ComponentStatus
from backend.app.sessions.store import InMemorySessionStore
from backend.tests.conftest import ManualClock


class AlwaysGroundedTestVerifier:
    """Test-only grounding verifier validating deterministic lexicon output."""

    verifier_id = "test_verifier"
    is_test_fixture = True
    timeout_seconds = 1.0

    async def health(self) -> ComponentReadiness:
        return ComponentReadiness(status=ComponentStatus.READY, detail="test verifier")

    async def verify(
        self,
        *,
        generated_text: str,
        semantic_evidence: list[GlossEvidenceEntry],
        context_history: list[ContextTurn],
        target_spoken_language: SpokenLanguage,
    ) -> GroundingVerdict:
        _ = (generated_text, semantic_evidence, context_history, target_spoken_language)
        return GroundingVerdict(grounded=True)


def _entry(
    *,
    gloss: str,
    sign_lang: SignLanguage,
    spoken_lang: SpokenLanguage,
    meaning: str,
    concept_id: str,
    asset_id: str | None = None,
    domain: str = "general",
    grammar: list[str] | None = None,
    meanings_extra: list[LanguageMeaning] | None = None,
) -> GlossEvidenceEntry:
    meanings = [LanguageMeaning(spoken_language=spoken_lang, meaning_text=meaning)]
    if meanings_extra:
        meanings.extend(meanings_extra)
    return GlossEvidenceEntry(
        gloss_id=f"g_{concept_id}",
        normalized_gloss=gloss,
        sign_language=sign_lang,
        concept=SemanticConcept(concept_id=concept_id, canonical_name=concept_id, domain=domain),
        meanings=meanings,
        grammatical_properties=grammar or [],
        sign_asset_id=asset_id,
        provenance=EvidenceProvenance(
            source_dataset="test_verified_bundle",
            dataset_version="1.0.0",
            lexicon_version="1.0.0",
            license_id="TEST-ONLY",
            dialect="cairo",
            source_type="test_fixture",
            verified_by="deaf_expert_1",
            verified_at=datetime(2026, 12, 1, tzinfo=UTC),
        ),
        verification_state=VerificationState.VERIFIED,
        evidence_confidence=0.95,
    )


@pytest.mark.anyio
async def test_sign_to_text_nlp_verified_partial_and_abstention() -> None:
    reg = InMemoryEvidenceRegistry(allow_test_fixtures=True)
    reg.register(
        _entry(
            gloss="مستشفى",
            sign_lang=SignLanguage.ESL,
            spoken_lang=SpokenLanguage.AR_EG,
            meaning="المستشفى",
            concept_id="C_HOSPITAL",
            meanings_extra=[
                LanguageMeaning(spoken_language=SpokenLanguage.AR_MSA, meaning_text="المستشفى")
            ],
        )
    )
    engine = SignToTextNLPEngine(
        cv_boundary=CVBoundaryService(acceptance_threshold=0.70, allow_arsl_research=False),
        evidence_registry=reg,
        nlp_provider=NotConfiguredNLPProvider(),
        grounding_verifier=AlwaysGroundedTestVerifier(),
        allow_test_fixtures=True,
    )

    # 1. Verified gloss with NMS question cue -> ar-EG default + speakable TTS handoff
    ok_req = SignToTextNLPRequest(
        request_id="req_s2t_1",
        cv_input=CanonicalCVPredictionInput(
            request_id="req_s2t_1",
            session_id="s1",
            sequence_id="seq1",
            sign_language=SignLanguage.ESL,
            glosses=[GlossPrediction(gloss="مستشفى", confidence=0.91)],
            confidence=0.91,
            status=PredictionStatus.ACCEPTED,
            calibration_status=CalibrationStatus.CALIBRATED,
            model_id="esl-1",
            model_version="0.1",
        ),
        non_manual_signals=NonManualSignalMetadata(question_cue=True),
    )
    ok_res = await engine.translate(ok_req)
    assert ok_res.status == NLPResultStatus.SUCCESS
    assert ok_res.confirmed is True
    assert ok_res.target_spoken_language == SpokenLanguage.AR_EG
    assert ok_res.translated_text == "المستشفى؟"
    assert ok_res.tts_handoff is not None and ok_res.tts_handoff.speakable is True

    # 2. Style switch ar-MSA keeps underlying ESL sign track
    msa_req = ok_req.model_copy(
        update={
            "request_id": "req_s2t_msa",
            "target_style": SpokenOutputStyle.MODERN_STANDARD_ARABIC,
            "non_manual_signals": NonManualSignalMetadata(negation_cue=True),
        }
    )
    msa_res = await engine.translate(msa_req)
    assert msa_res.status == NLPResultStatus.SUCCESS
    assert msa_res.sign_language == SignLanguage.ESL
    assert msa_res.target_spoken_language == SpokenLanguage.AR_MSA
    assert msa_res.translated_text == "لا المستشفى"

    # 3. Partial verified sequence -> PARTIAL, unconfirmed, non-speakable
    partial_req = SignToTextNLPRequest(
        request_id="req_s2t_partial",
        cv_input=CanonicalCVPredictionInput(
            request_id="req_s2t_partial",
            session_id="s1",
            sequence_id="seq2",
            sign_language=SignLanguage.ESL,
            glosses=[
                GlossPrediction(gloss="مستشفى", confidence=0.90),
                GlossPrediction(gloss="كلمة_مش_موجودة", confidence=0.89),
            ],
            confidence=0.89,
            status=PredictionStatus.ACCEPTED,
            calibration_status=CalibrationStatus.CALIBRATED,
            model_id="esl-1",
            model_version="0.1",
        ),
    )
    part_res = await engine.translate(partial_req)
    assert part_res.status == NLPResultStatus.PARTIAL
    assert part_res.confirmed is False
    assert part_res.unsupported_concepts == ["كلمة_مش_موجودة"]
    assert part_res.tts_handoff is not None and part_res.tts_handoff.speakable is False

    # 4. Completely unsupported gloss -> UNSUPPORTED abstention
    unsup_req = partial_req.model_copy(
        update={
            "request_id": "req_s2t_unsup",
            "cv_input": partial_req.cv_input.model_copy(
                update={"glosses": [GlossPrediction(gloss="غير_معروف", confidence=0.90)]}
            ),
        }
    )
    unsup_res = await engine.translate(unsup_req)
    assert unsup_res.status == NLPResultStatus.UNSUPPORTED
    assert unsup_res.translated_text is None
    assert unsup_res.confirmed is False


@pytest.mark.anyio
async def test_text_to_sign_grammar_ordering_and_missing_asset_blocking() -> None:
    reg = InMemoryEvidenceRegistry(allow_test_fixtures=True)
    reg.register(
        _entry(
            gloss="بكرة",
            sign_lang=SignLanguage.ESL,
            spoken_lang=SpokenLanguage.AR_EG,
            meaning="بكرة",
            concept_id="C_TOMORROW",
            asset_id="asset_esl_tomorrow",
            domain="time",
        )
    )
    reg.register(
        _entry(
            gloss="مستشفى",
            sign_lang=SignLanguage.ESL,
            spoken_lang=SpokenLanguage.AR_EG,
            meaning="مستشفى",
            concept_id="C_HOSP",
            asset_id="asset_esl_hospital",
        )
    )
    reg.register(
        _entry(
            gloss="فين",
            sign_lang=SignLanguage.ESL,
            spoken_lang=SpokenLanguage.AR_EG,
            meaning="فين",
            concept_id="C_WHERE",
            asset_id=None,  # Missing verified avatar animation asset!
            grammar=["wh_question"],
        )
    )

    engine = TextToSignTranslationEngine(evidence_registry=reg)

    # Case A: All verified assets exist -> PLAYABLE_VERIFIED & ESL Time->Topic ordering applied!
    res_ok = await engine.translate(
        TextToSignRequest(
            request_id="t2s_1",
            source_text="مستشفى بكرة",
            sign_language=SignLanguage.ESL,
            spoken_language=SpokenLanguage.AR_EG,
        )
    )
    assert res_ok.status == NLPResultStatus.SUCCESS
    assert res_ok.avatar_payload.playable is True
    assert res_ok.avatar_payload.validation_status == AvatarValidationStatus.PLAYABLE_VERIFIED
    assert res_ok.avatar_payload.grammar_template_applied == (
        GrammarOrderingRule.ESL_TOPIC_COMMENT_WH_NEG_FINAL.value
    )
    # Time gloss ("بكرة") moved BEFORE topic ("مستشفى") cleanly by ESL grammar orderer!
    assert [u.gloss for u in res_ok.avatar_payload.sign_units] == ["بكرة", "مستشفى"]

    # Case B: Missing asset on WH question -> PARTIAL & playable strictly False!
    res_missing_asset = await engine.translate(
        TextToSignRequest(
            request_id="t2s_2",
            source_text="مستشفى فين بكرة؟",
            sign_language=SignLanguage.ESL,
            spoken_language=SpokenLanguage.AR_EG,
        )
    )
    assert res_missing_asset.status == NLPResultStatus.PARTIAL
    assert res_missing_asset.avatar_payload.playable is False
    assert "C_WHERE" in res_missing_asset.missing_sign_assets
    # WH question placed at the end per ESL grammar rule even though spoken text had it middle
    assert [u.gloss for u in res_missing_asset.avatar_payload.sign_units] == [
        "بكرة",
        "مستشفى",
        "فين",
    ]
    assert res_missing_asset.avatar_payload.sign_units[-1].non_manual_instructions is not None
    assert (
        res_missing_asset.avatar_payload.sign_units[-1].non_manual_instructions.question_brow_cue
        is True
    )

    # Case C: Completely unknown concept -> UNSUPPORTED
    res_unknown = await engine.translate(
        TextToSignRequest(
            request_id="t2s_3",
            source_text="موضوع غير مسجل",
            sign_language=SignLanguage.ESL,
            spoken_language=SpokenLanguage.AR_EG,
        )
    )
    assert res_unknown.status == NLPResultStatus.UNSUPPORTED
    assert res_unknown.avatar_payload.playable is False

    # Case D: Secondary ASL <-> English track with numbers and named entity preserved cleanly
    reg.register(
        _entry(
            gloss="HELLO",
            sign_lang=SignLanguage.ASL,
            spoken_lang=SpokenLanguage.EN,
            meaning="hello",
            concept_id="C_ASL_HELLO",
            asset_id="asset_asl_hello",
        )
    )
    res_asl = await engine.translate(
        TextToSignRequest(
            request_id="t2s_asl_1",
            source_text="Hello Tariq 2026?",
            sign_language=SignLanguage.ASL,
            spoken_language=SpokenLanguage.EN,
        )
    )
    assert res_asl.status == NLPResultStatus.PARTIAL  # Tariq & 2026 unresolved, HELLO verified
    assert res_asl.avatar_payload.playable is False
    assert "Tariq" in res_asl.unsupported_tokens
    assert "2026" in res_asl.unsupported_tokens
    assert any(e.text == "Tariq" for e in res_asl.analysis.named_entities)
    assert "2026" in res_asl.analysis.quantities
    assert res_asl.avatar_payload.sign_units[0].gloss == "HELLO"


def test_avatar_payload_rejects_playable_with_unverified_signs() -> None:
    with pytest.raises(ValueError, match="playable=True"):
        AvatarPayload(
            sequence_id="seq_bad",
            sign_language=SignLanguage.ESL,
            grammar_template_applied="esl_topic_comment_wh_neg_final",
            sign_units=[
                AvatarSignUnit(
                    order_index=0,
                    concept_id="C_UNVERIFIED",
                    gloss="TEST",
                    sign_asset_id=None,
                    is_verified_asset=False,
                )
            ],
            playable=True,
        )

    valid_unplayable = AvatarPayload(
        sequence_id="seq_safe",
        sign_language=SignLanguage.ESL,
        grammar_template_applied="esl_topic_comment_wh_neg_final",
        sign_units=[],
        playable=False,
    )
    ok, _ = AvatarPayloadValidator().validate(valid_unplayable)
    assert ok is True


def test_cv_boundary_rejects_raw_tensors_and_isolates_karsl_candidates() -> None:
    with pytest.raises(CVPayloadValidationError, match="Raw CV tensor"):
        reject_raw_tensor_payload({"keypoints": [[0.1] * 126], "sign_language": "ESL"})

    karsl_raw = {
        "status": "research_candidate",
        "confirmed": False,
        "candidate": {"class_id": 12, "label": "hello", "label_arabic": "مرحبا", "score": 0.45},
        "confidence": 0.45,
        "model_version": "karsl-502-v1",
        "calibration_version": "temp-v1",
    }
    adapted = adapt_karsl_research_candidate(karsl_raw)
    assert adapted.confirmed is False
    assert adapted.is_research_only is True
    assert adapted.sign_language == SignLanguage.ARSL
    assert adapted.esl_eligible is False


@pytest.mark.anyio
async def test_session_context_isolation_ttl_clearing_and_ambiguity() -> None:
    clock = ManualClock()
    store = InMemorySessionStore(ttl_seconds=60, max_context_turns=5, clock=clock)
    ctx_mgr = SessionContextManager(store)

    pair = LanguagePair(sign_language=SignLanguage.ESL, spoken_language=SpokenLanguage.AR_EG)
    s1 = await store.create(SessionCreateRequest(language_pair=pair))
    s2 = await store.create(SessionCreateRequest(language_pair=pair))

    await store.append_context_turn(
        s1.session_id,
        ContextTurn(
            request_id="t1",
            direction=TranslationDirection.SIGN_TO_SPEECH,
            sign_language="ESL",
            spoken_language="ar-EG",
            glosses=["مستشفى"],
            text="المستشفى",
            confirmed=True,
            timestamp=datetime.now(UTC),
        ),
    )

    # Session 2 must NOT see Session 1's turn, and pronoun reference flags insufficient context
    c2 = await ctx_mgr.get_bounded_context(
        session_id=s2.session_id,
        language_pair=pair,
        use_context=True,
        source_text_or_glosses="ده فين",
    )
    assert c2.turns_used == []
    assert c2.insufficient_context is True

    # Session 1 sees its own turn, then clears context cleanly
    c1 = await ctx_mgr.get_bounded_context(
        session_id=s1.session_id,
        language_pair=pair,
        use_context=True,
        source_text_or_glosses="ده فين",
    )
    assert len(c1.turns_used) == 1
    assert c1.reference_candidates == ["المستشفى"]

    await ctx_mgr.clear_context(s1.session_id)
    c1_after = await ctx_mgr.get_bounded_context(
        session_id=s1.session_id,
        language_pair=pair,
        use_context=True,
        source_text_or_glosses="ده فين",
    )
    assert c1_after.turns_used == []
    assert c1_after.insufficient_context is True
