"""Semantic evidence model and language-isolated multi-dataset evidence registry."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from backend.app.errors import LanguageBoundaryError
from backend.app.nlp.normalization import NormalizedGlossToken, normalize_gloss_text
from backend.app.schemas.common import SignLanguage, SpokenLanguage
from backend.app.schemas.cv import FORBIDDEN_ESL_DATASET_MARKERS, UnitConfidence


class VerificationState(StrEnum):
    """Verification status for semantic evidence entries."""

    VERIFIED = "verified"
    CANDIDATE = "candidate"
    UNVERIFIED = "unverified"
    REJECTED = "rejected"
    DEPRECATED = "deprecated"


class SemanticConcept(BaseModel):
    """Typed semantic concept grounded by an approved lexicon or corpus."""

    model_config = ConfigDict(extra="forbid")

    concept_id: str = Field(min_length=1)
    canonical_name: str = Field(min_length=1)
    domain: str = Field(default="general", min_length=1)
    description: str | None = None


class LanguageMeaning(BaseModel):
    """Language-specific meaning attached to a verified semantic concept."""

    model_config = ConfigDict(extra="forbid")

    spoken_language: SpokenLanguage
    meaning_text: str = Field(min_length=1)
    language_register: str = Field(default="standard", min_length=1)
    example_usage: str | None = None


class EvidenceProvenance(BaseModel):
    """Per-entry dataset/license provenance within a controlled lexicon bundle."""

    model_config = ConfigDict(extra="forbid")

    source_dataset: str = Field(min_length=1)
    dataset_version: str = Field(min_length=1)
    lexicon_version: str = Field(min_length=1)
    license_id: str = Field(min_length=1)
    dialect: str = Field(min_length=1)
    source_type: Literal["curated_lexicon", "annotated_corpus", "test_fixture"]
    verified_by: str | None = None
    verified_at: datetime | None = None
    evidence_uri: str | None = None
    license_restrictions: str | None = None
    reviewer_notes: str | None = None
    created_at: datetime | None = None
    adr_001_compliant: bool = True

    @field_validator("verified_at", "created_at")
    @classmethod
    def _ensure_utc(cls, value: datetime | None) -> datetime | None:
        if value is not None and (value.tzinfo is None or value.utcoffset() is None):
            raise ValueError("Timestamp fields in EvidenceProvenance must be timezone-aware UTC.")
        return value.astimezone(UTC) if value is not None else None


class GlossEvidenceEntry(BaseModel):
    """Verified or candidate semantic evidence linking a gloss ID to concept meanings."""

    model_config = ConfigDict(extra="forbid")

    gloss_id: str = Field(min_length=1)
    normalized_gloss: str = Field(min_length=1)
    canonical_lemma: str | None = None
    sign_language: SignLanguage
    is_research_only: bool = False
    concept: SemanticConcept
    meanings: list[LanguageMeaning] = Field(min_length=1)
    definitions: list[str] = Field(default_factory=list)
    grammatical_properties: list[str] = Field(default_factory=list)
    regional_variation: list[str] = Field(default_factory=list)
    synonyms: list[str] = Field(default_factory=list)
    contextual_usage: list[str] = Field(default_factory=list)
    example_sentence_refs: list[str] = Field(default_factory=list)
    sign_asset_id: str | None = None
    version: str = "1.0.0"
    provenance: EvidenceProvenance
    verification_state: VerificationState = VerificationState.UNVERIFIED
    evidence_confidence: UnitConfidence
    context_refs: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_provenance_and_adr_001(self) -> GlossEvidenceEntry:
        if self.sign_language == SignLanguage.ARSL and not self.is_research_only:
            raise ValueError("ArSL evidence entries must set is_research_only=True per ADR-001.")
        if self.sign_language == SignLanguage.ESL:
            lowered = self.provenance.source_dataset.lower()
            if any(marker in lowered for marker in FORBIDDEN_ESL_DATASET_MARKERS):
                raise ValueError(
                    "ArSL datasets (ArabSign, KArSL, Isharah-500) cannot be registered as ESL."
                )
        if not self.provenance.adr_001_compliant:
            raise ValueError("Evidence entries must satisfy ADR-001 compliance.")
        if self.verification_state == VerificationState.VERIFIED:
            if not self.provenance.verified_by or not self.provenance.verified_by.strip():
                raise ValueError("VERIFIED evidence entries require provenance.verified_by.")
            if self.provenance.verified_at is None:
                raise ValueError("VERIFIED evidence entries require provenance.verified_at.")
        return self


class SemanticEvidenceResolution(BaseModel):
    """Outcome of resolving normalized gloss tokens against a language-scoped registry."""

    model_config = ConfigDict(extra="forbid")

    sign_language: SignLanguage
    target_spoken_language: SpokenLanguage
    lexicon_version: str | None = None
    resolved_entries: list[GlossEvidenceEntry] = Field(default_factory=list)
    unresolved_glosses: list[str] = Field(default_factory=list)
    unverified_glosses: list[str] = Field(default_factory=list)
    has_verified_evidence_for_all: bool = False


@runtime_checkable
class EvidenceRegistry(Protocol):
    """Abstraction over language-specific verified sign-language semantic evidence."""

    def lexicon_version(self, sign_language: SignLanguage) -> str | None: ...

    def has_verified_entries(self, sign_language: SignLanguage) -> bool: ...

    def resolve(
        self,
        tokens: list[NormalizedGlossToken],
        *,
        sign_language: SignLanguage,
        target_spoken_language: SpokenLanguage,
        allow_arsl_research: bool = False,
    ) -> SemanticEvidenceResolution: ...


class InMemoryEvidenceRegistry:
    """In-memory semantic evidence store supporting multi-dataset bundles safely.

    - Empty by default (zero invented ESL entries).
    - Enforces a single controlled ``lexicon_version`` bundle per sign language.
    - Allows multiple independently versioned ``source_dataset`` sources inside one
      bundle while rejecting conflicting versions for the same ``source_dataset``.
    - Rejects conflicting duplicate ``(sign_language, lookup_key)`` entries.
    """

    def __init__(
        self,
        entries: list[GlossEvidenceEntry] | None = None,
        *,
        lexicon_versions: dict[SignLanguage, str] | None = None,
        allow_test_fixtures: bool = False,
    ) -> None:
        self.allow_test_fixtures = allow_test_fixtures
        self._entries: dict[tuple[SignLanguage, str], GlossEvidenceEntry] = {}
        self._lexicon_versions: dict[SignLanguage, str] = dict(lexicon_versions or {})
        self._dataset_versions: dict[tuple[SignLanguage, str], str] = {}
        self._concept_ids: dict[tuple[SignLanguage, str], str] = {}
        for entry in entries or []:
            self.register(entry)

    def register(self, entry: GlossEvidenceEntry) -> None:
        """Register an entry strictly scoped to its declared sign language."""
        if entry.provenance.source_type == "test_fixture" and not self.allow_test_fixtures:
            raise ValueError(
                "test_fixture provenance is restricted to explicit testing configuration."
            )

        _, lookup_key = normalize_gloss_text(
            entry.normalized_gloss,
            sign_language=entry.sign_language,
        )
        if not lookup_key:
            raise ValueError("Cannot register an empty normalized_gloss.")

        existing_lex = self._lexicon_versions.get(entry.sign_language)
        if existing_lex is not None and existing_lex != entry.provenance.lexicon_version:
            raise ValueError(
                f"Mixed lexicon_version for {entry.sign_language.value}: "
                f"{existing_lex!r} != {entry.provenance.lexicon_version!r}."
            )

        ds_key = (entry.sign_language, entry.provenance.source_dataset)
        existing_ds = self._dataset_versions.get(ds_key)
        if existing_ds is not None and existing_ds != entry.provenance.dataset_version:
            raise ValueError(
                f"Mixed dataset_version for ({entry.sign_language.value}, "
                f"{entry.provenance.source_dataset!r}): "
                f"{existing_ds!r} != {entry.provenance.dataset_version!r}."
            )

        key = (entry.sign_language, lookup_key)
        if key in self._entries:
            existing = self._entries[key]
            if existing == entry:
                return
            raise ValueError(
                f"Conflicting semantic evidence entry for ({entry.sign_language.value}, {entry.normalized_gloss!r})."
            )

        concept_key = (entry.sign_language, entry.concept.concept_id)
        existing_gloss_key = self._concept_ids.get(concept_key)
        if existing_gloss_key is not None and existing_gloss_key != lookup_key:
            raise ValueError(
                f"Conflicting concept_id '{entry.concept.concept_id}' mapped to different "
                f"canonical glosses in {entry.sign_language.value}."
            )

        self._entries[key] = entry
        self._concept_ids[concept_key] = lookup_key
        self._lexicon_versions[entry.sign_language] = entry.provenance.lexicon_version
        self._dataset_versions[ds_key] = entry.provenance.dataset_version

    def ingest_verified_entry(self, entry: GlossEvidenceEntry) -> None:
        """Controlled ingestion enforcing VERIFIED status and non-test-fixture production guard."""
        if entry.verification_state != VerificationState.VERIFIED:
            raise ValueError(
                f"Only VERIFIED entries can be ingested through controlled production ingestion "
                f"(received status='{entry.verification_state.value}')."
            )
        self.register(entry)

    def lookup_for_text_to_sign(
        self,
        terms: list[str],
        *,
        sign_language: SignLanguage,
        source_spoken_language: SpokenLanguage,
        allow_arsl_research: bool = False,
    ) -> tuple[list[GlossEvidenceEntry], list[str]]:
        """Reverse lookup from spoken words/phrases strictly against VERIFIED entries."""
        if sign_language == SignLanguage.ARSL and not allow_arsl_research:
            raise LanguageBoundaryError(
                "ArSL lexicon lookup is disabled when allow_arsl_research=False.",
                details={"sign_language": sign_language.value},
            )

        matched: list[GlossEvidenceEntry] = []
        unresolved: list[str] = []
        # Index verified entries matching spoken language by casefolded meaning text & synonyms.
        candidates: dict[str, GlossEvidenceEntry] = {}
        for (lang, _), entry in self._entries.items():
            if lang != sign_language:
                continue
            if entry.verification_state != VerificationState.VERIFIED:
                continue
            if entry.provenance.source_type == "test_fixture" and not self.allow_test_fixtures:
                continue
            for m in entry.meanings:
                if m.spoken_language == source_spoken_language:
                    candidates.setdefault(m.meaning_text.strip().casefold(), entry)
            for syn in entry.synonyms:
                candidates.setdefault(syn.strip().casefold(), entry)
            candidates.setdefault(entry.normalized_gloss.strip().casefold(), entry)

        for term in terms:
            cleaned = term.strip().casefold()
            hit = candidates.get(cleaned)
            if hit is None:
                unresolved.append(term)
            else:
                matched.append(hit)
        return matched, unresolved

    def lexicon_version(self, sign_language: SignLanguage) -> str | None:
        return self._lexicon_versions.get(sign_language)

    def has_verified_entries(self, sign_language: SignLanguage) -> bool:
        return any(
            lang == sign_language
            and entry.verification_state == VerificationState.VERIFIED
            and (self.allow_test_fixtures or entry.provenance.source_type != "test_fixture")
            for (lang, _), entry in self._entries.items()
        )

    def resolve(
        self,
        tokens: list[NormalizedGlossToken],
        *,
        sign_language: SignLanguage,
        target_spoken_language: SpokenLanguage,
        allow_arsl_research: bool = False,
    ) -> SemanticEvidenceResolution:
        """Resolve glosses strictly within sign_language; never cross-pollinate ArSL -> ESL."""
        if sign_language == SignLanguage.ARSL and not allow_arsl_research:
            raise LanguageBoundaryError(
                "ArSL semantic evidence lookup is disabled when allow_arsl_research=False.",
                details={"sign_language": sign_language.value},
            )

        resolved: list[GlossEvidenceEntry] = []
        unresolved: list[str] = []
        unverified: list[str] = []

        for token in tokens:
            if token.sign_language != sign_language:
                raise LanguageBoundaryError(
                    "Token sign language does not match evidence resolution sign language.",
                    details={
                        "token_sign_language": token.sign_language.value,
                        "expected_sign_language": sign_language.value,
                    },
                )

            entry = self._entries.get((sign_language, token.lookup_key))
            if entry is None:
                unresolved.append(token.normalized_gloss)
                continue

            if entry.provenance.source_type == "test_fixture" and not self.allow_test_fixtures:
                unverified.append(token.normalized_gloss)
                continue

            has_target_meaning = any(
                meaning.spoken_language == target_spoken_language for meaning in entry.meanings
            )
            if not has_target_meaning:
                unresolved.append(token.normalized_gloss)
                continue

            if entry.verification_state != VerificationState.VERIFIED:
                unverified.append(token.normalized_gloss)
                continue

            resolved.append(entry)

        all_verified = (
            len(tokens) > 0
            and len(unresolved) == 0
            and len(unverified) == 0
            and len(resolved) == len(tokens)
        )

        return SemanticEvidenceResolution(
            sign_language=sign_language,
            target_spoken_language=target_spoken_language,
            lexicon_version=self.lexicon_version(sign_language),
            resolved_entries=resolved,
            unresolved_glosses=unresolved,
            unverified_glosses=unverified,
            has_verified_evidence_for_all=all_verified,
        )
