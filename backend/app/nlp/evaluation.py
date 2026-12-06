"""Evaluation schemas, release threshold policy, and honest metrics."""

from __future__ import annotations

import math
import unicodedata
from datetime import UTC, datetime
from enum import StrEnum
from typing import Annotated, Literal

from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from backend.app.schemas.common import LanguagePair
from backend.app.schemas.translation import TranslationProviderStatus, TranslationResponse


def _reject_bool_value(value: object) -> object:
    if isinstance(value, bool):
        raise ValueError("Numeric field must be a finite number, not bool.")
    return value


def _validate_finite_unit_interval(value: float) -> float:
    if isinstance(value, bool):
        raise ValueError("Rate/confidence value must be a finite float in [0.0, 1.0], not bool.")
    if not math.isfinite(value) or value < 0.0 or value > 1.0:
        raise ValueError("Rate/confidence value must be a finite float between 0.0 and 1.0.")
    return float(value)


def _validate_finite_iaa(value: float) -> float:
    if isinstance(value, bool):
        raise ValueError(
            "Inter-annotator agreement must be a finite float in [-1.0, 1.0], not bool."
        )
    if not math.isfinite(value) or value < -1.0 or value > 1.0:
        raise ValueError("Inter-annotator agreement must be a finite float between -1.0 and 1.0.")
    return float(value)


def _validate_finite_latency_ms(value: float) -> float:
    if isinstance(value, bool):
        raise ValueError("Latency must be a finite non-negative float, not bool.")
    if not math.isfinite(value) or value < 0.0:
        raise ValueError("Latency must be a finite non-negative float (>= 0.0).")
    return float(value)


def _validate_positive_finite_latency_ms(value: float) -> float:
    if isinstance(value, bool):
        raise ValueError("Latency threshold must be a finite positive float, not bool.")
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError("Latency threshold must be a finite positive float (> 0.0).")
    return float(value)


# Strict finite numeric types used across all evaluation models so NaN, +/-inf,
# out-of-range values, and booleans are always rejected at schema validation time.
UnitConfidence = Annotated[
    float,
    BeforeValidator(_reject_bool_value),
    AfterValidator(_validate_finite_unit_interval),
]
FiniteIAAFloat = Annotated[
    float,
    BeforeValidator(_reject_bool_value),
    AfterValidator(_validate_finite_iaa),
]
NonNegativeFiniteFloat = Annotated[
    float,
    BeforeValidator(_reject_bool_value),
    AfterValidator(_validate_finite_latency_ms),
]
PositiveFiniteFloat = Annotated[
    float,
    BeforeValidator(_reject_bool_value),
    AfterValidator(_validate_positive_finite_latency_ms),
]
PositiveInt = Annotated[int, BeforeValidator(_reject_bool_value), Field(ge=1)]
NonNegativeInt = Annotated[int, BeforeValidator(_reject_bool_value), Field(ge=0)]


class EvaluationDatasetStatus(StrEnum):
    """Distinguishes unvalidated synthetic fixtures from curated benchmark datasets."""

    FIXTURE_ONLY = "fixture_only"
    VALIDATED_DATASET = "validated_dataset"


def _normalize_identifier(value: str, field_name: str) -> str:
    normalized = unicodedata.normalize("NFC", value).strip()
    if not normalized:
        raise ValueError(f"{field_name} must not be empty or whitespace-only.")
    return normalized


def _canonical_identity_key(normalized_id: str) -> str:
    """Canonical identity key aligned with approver identity policy (NFC + strip + casefold)."""
    return normalized_id.casefold()


def _validate_reviewer_ids(values: list[str], field_name: str) -> list[str]:
    """Normalize reviewer IDs with NFC + strip and reject canonical duplicates."""
    cleaned: list[str] = []
    seen_keys: set[str] = set()
    duplicates: list[str] = []
    for item in values:
        normalized = _normalize_identifier(item, field_name)
        key = _canonical_identity_key(normalized)
        if key in seen_keys:
            duplicates.append(normalized)
        seen_keys.add(key)
        cleaned.append(normalized)
    if duplicates:
        dups_display = ", ".join(sorted(set(duplicates)))
        raise ValueError(
            f"{field_name} must not contain duplicate reviewer identities: {dups_display}"
        )
    return cleaned


def _distinct_canonical_reviewer_count(values: list[str], field_name: str) -> int:
    return len({_canonical_identity_key(_normalize_identifier(v, field_name)) for v in values})


class ReleaseThresholdPolicy(BaseModel):
    """Versioned release threshold policy requiring auditable lead & domain approval.

    Default thresholds remain ``None`` (``draft_unapproved``) until explicitly approved;
    no arbitrary project-specific thresholds are invented in code, while vacuous
    boundary thresholds that disable gates (0.0 minimums, <=0 IAA, 100% hallucination,
    <=1 sample count, 0.0 annotation coverage) and non-finite floats are rejected.
    """

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    policy_id: str = Field(min_length=1)
    policy_version: str = Field(min_length=1)
    approved_by_technical_lead: bool = False
    approved_by_domain_expert: bool = False
    technical_lead_approver_id: str | None = None
    domain_expert_approver_id: str | None = None
    approved_at: datetime | None = None
    approval_record_uri: str | None = None
    approval_status: Literal["draft_unapproved", "approved"] = "draft_unapproved"
    min_evaluation_sample_count: PositiveInt | None = None
    min_hallucination_annotation_coverage: UnitConfidence | None = None
    min_exact_match_rate: UnitConfidence | None = None
    min_mean_token_f1: UnitConfidence | None = None
    max_actual_hallucination_rate: UnitConfidence | None = None
    min_abstention_recall: UnitConfidence | None = None
    min_human_adequacy_score: UnitConfidence | None = None
    min_inter_annotator_agreement: FiniteIAAFloat | None = None
    min_areg_reviewers: PositiveInt = 2
    min_esl_reviewers: PositiveInt = 2
    max_p95_latency_ms: PositiveFiniteFloat | None = None

    @field_validator("technical_lead_approver_id", "domain_expert_approver_id")
    @classmethod
    def _clean_approver_id(cls, value: str | None, info: object) -> str | None:
        if value is not None:
            field_name = getattr(info, "field_name", "approver_id")
            return _normalize_identifier(value, str(field_name))
        return None

    @field_validator("approval_record_uri")
    @classmethod
    def _clean_approval_record_uri(cls, value: str | None) -> str | None:
        if value is not None:
            return _normalize_identifier(value, "approval_record_uri")
        return None

    @field_validator("approved_at")
    @classmethod
    def _ensure_utc(cls, value: datetime | None) -> datetime | None:
        if value is not None and (value.tzinfo is None or value.utcoffset() is None):
            raise ValueError("approved_at must be timezone-aware UTC.")
        return value.astimezone(UTC) if value is not None else None

    @model_validator(mode="after")
    def _validate_approved_policy_completeness(self) -> ReleaseThresholdPolicy:
        if (
            self.technical_lead_approver_id is not None
            and self.domain_expert_approver_id is not None
            and _canonical_identity_key(self.technical_lead_approver_id)
            == _canonical_identity_key(self.domain_expert_approver_id)
        ):
            raise ValueError(
                "technical_lead_approver_id and domain_expert_approver_id must belong to "
                "distinct independent approvers."
            )
        if self.approval_status != "approved":
            return self
        if not self.approved_by_technical_lead or not self.approved_by_domain_expert:
            raise ValueError(
                "An approved ReleaseThresholdPolicy requires both technical lead "
                "and domain-expert approval."
            )
        if not self.technical_lead_approver_id:
            raise ValueError(
                "An approved ReleaseThresholdPolicy requires technical_lead_approver_id."
            )
        if not self.domain_expert_approver_id:
            raise ValueError(
                "An approved ReleaseThresholdPolicy requires domain_expert_approver_id."
            )
        if self.approved_at is None:
            raise ValueError("An approved ReleaseThresholdPolicy requires approved_at.")
        if not self.approval_record_uri:
            raise ValueError("An approved ReleaseThresholdPolicy requires approval_record_uri.")

        required_thresholds = (
            self.min_evaluation_sample_count,
            self.min_hallucination_annotation_coverage,
            self.min_exact_match_rate,
            self.min_mean_token_f1,
            self.max_actual_hallucination_rate,
            self.min_abstention_recall,
            self.min_human_adequacy_score,
            self.min_inter_annotator_agreement,
            self.max_p95_latency_ms,
        )
        if any(value is None for value in required_thresholds):
            raise ValueError(
                "An approved ReleaseThresholdPolicy must specify all required numeric thresholds."
            )

        # Reject vacuous boundary thresholds that effectively disable evaluation gates.
        if self.min_evaluation_sample_count is not None and self.min_evaluation_sample_count <= 1:
            raise ValueError("min_evaluation_sample_count must be >= 2 in an approved policy.")
        if (
            self.min_hallucination_annotation_coverage is not None
            and self.min_hallucination_annotation_coverage <= 0.0
        ):
            raise ValueError(
                "min_hallucination_annotation_coverage must be > 0.0 in an approved policy."
            )
        if self.min_exact_match_rate is not None and self.min_exact_match_rate <= 0.0:
            raise ValueError("min_exact_match_rate must be > 0.0 in an approved policy.")
        if self.min_mean_token_f1 is not None and self.min_mean_token_f1 <= 0.0:
            raise ValueError("min_mean_token_f1 must be > 0.0 in an approved policy.")
        if self.min_abstention_recall is not None and self.min_abstention_recall <= 0.0:
            raise ValueError("min_abstention_recall must be > 0.0 in an approved policy.")
        if self.min_human_adequacy_score is not None and self.min_human_adequacy_score <= 0.0:
            raise ValueError("min_human_adequacy_score must be > 0.0 in an approved policy.")
        if (
            self.min_inter_annotator_agreement is not None
            and self.min_inter_annotator_agreement <= 0.0
        ):
            raise ValueError("min_inter_annotator_agreement must be > 0.0 in an approved policy.")
        if (
            self.max_actual_hallucination_rate is not None
            and self.max_actual_hallucination_rate >= 1.0
        ):
            raise ValueError("max_actual_hallucination_rate must be < 1.0 in an approved policy.")
        return self


class HumanEvaluationSignOff(BaseModel):
    """Auditable native reviewer and dataset provenance sign-off metadata."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    native_areg_reviewers_approved: bool = False
    native_esl_reviewers_approved: bool = False
    areg_reviewer_ids: list[str] = Field(default_factory=list)
    esl_reviewer_ids: list[str] = Field(default_factory=list)
    human_adequacy_score: UnitConfidence | None = None
    egyptian_dialect_adequacy: UnitConfidence | None = None
    inter_annotator_agreement: FiniteIAAFloat | None = None
    dataset_provenance_verified: bool = False
    split_isolation_verified: bool = False
    provenance_record_uri: str | None = None
    split_audit_record_uri: str | None = None
    signed_off_at: datetime | None = None

    @field_validator("areg_reviewer_ids")
    @classmethod
    def _clean_areg_reviewers(cls, values: list[str]) -> list[str]:
        return _validate_reviewer_ids(values, "areg_reviewer_ids")

    @field_validator("esl_reviewer_ids")
    @classmethod
    def _clean_esl_reviewers(cls, values: list[str]) -> list[str]:
        return _validate_reviewer_ids(values, "esl_reviewer_ids")

    @field_validator("provenance_record_uri", "split_audit_record_uri")
    @classmethod
    def _clean_optional_uri(cls, value: str | None) -> str | None:
        if value is not None:
            stripped = value.strip()
            if not stripped:
                raise ValueError("Audit/provenance URI must not be blank when provided.")
            return stripped
        return None

    @field_validator("signed_off_at")
    @classmethod
    def _ensure_utc(cls, value: datetime | None) -> datetime | None:
        if value is not None and (value.tzinfo is None or value.utcoffset() is None):
            raise ValueError("signed_off_at must be timezone-aware UTC.")
        return value.astimezone(UTC) if value is not None else None


class EvaluationSample(BaseModel):
    """Single reference sample for offline NLP evaluation."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    sample_id: str = Field(min_length=1)
    language_pair: LanguagePair
    expected_text: str | None = None
    expected_concept_ids: list[str] = Field(default_factory=list)
    expect_abstention: bool = False
    fixture_dialect_markers: list[str] = Field(default_factory=list)
    human_verified_hallucination: bool | None = None

    @field_validator("sample_id")
    @classmethod
    def _clean_sample_id(cls, value: str) -> str:
        return _normalize_identifier(value, "sample_id")


class SampleEvaluationResult(BaseModel):
    """Per-sample evaluation metrics separating metadata checks from actual grounding."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    sample_id: str
    exact_match: bool | None = None
    token_f1: UnitConfidence | None = None
    reported_concept_recall: UnitConfidence | None = None
    reported_concept_precision: UnitConfidence | None = None
    unsupported_reported_concept_rate: UnitConfidence | None = None
    metadata_unsupported_concept_detected: bool
    verified_hallucination_detected: bool | None = None
    fixture_dialect_marker_hit_rate: UnitConfidence | None = None
    abstained: bool
    expected_abstention: bool
    abstention_appropriate: bool
    latency_ms: NonNegativeFiniteFloat

    @field_validator("sample_id")
    @classmethod
    def _clean_sample_id(cls, value: str) -> str:
        return _normalize_identifier(value, "sample_id")


class BenchmarkSummary(BaseModel):
    """Aggregate benchmark report enforcing policy thresholds and human sign-off.

    Metric semantics:
    - ``verified_hallucination_sample_count`` and ``hallucination_annotation_coverage``
      report how many samples in ``sample_count`` carry independent human or NLI
      hallucination verification; partial annotation never represents the unverified slice.
    - ``actual_hallucination_rate`` is computed solely over the independently verified
      samples (``hallucinations / verified_hallucination_sample_count``) and is ``None``
      when zero samples have independent verification.
    - ``false_acceptance_rate`` is ``false_acceptances / len(expected_abstentions)``—the
      proportion of ``expect_abstention=True`` samples erroneously not abstained—and is
      ``None`` when no expected-abstention samples exist in the evaluation set.
    """

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    dataset_id: str = Field(min_length=1)
    dataset_version: str = Field(min_length=1)
    dataset_status: EvaluationDatasetStatus = EvaluationDatasetStatus.FIXTURE_ONLY
    claims_production_readiness: bool = False
    release_policy: ReleaseThresholdPolicy | None = None
    sample_count: PositiveInt
    verified_hallucination_sample_count: NonNegativeInt | None = Field(
        default=None,
        description=(
            "Number of samples with independent human or NLI hallucination verification; "
            "partial annotation never represents the full evaluation dataset."
        ),
    )
    hallucination_annotation_coverage: UnitConfidence | None = Field(
        default=None,
        description=(
            "Fraction of sample_count independently verified for hallucination "
            "(verified_hallucination_sample_count / sample_count)."
        ),
    )
    exact_match_rate: UnitConfidence | None = None
    mean_token_f1: UnitConfidence | None = None
    mean_reported_concept_recall: UnitConfidence | None = None
    mean_reported_concept_precision: UnitConfidence | None = None
    unsupported_reported_concept_rate: UnitConfidence | None = None
    metadata_unsupported_concept_rate: UnitConfidence
    actual_hallucination_rate: UnitConfidence | None = Field(
        default=None,
        description=(
            "Hallucination rate among independently verified samples only; does not represent "
            "unverified samples, and is None when verified_hallucination_sample_count == 0."
        ),
    )
    egyptian_dialect_fidelity: UnitConfidence | None = None
    abstention_rate: UnitConfidence = Field(
        description="Proportion of all evaluated samples where the system abstained."
    )
    abstention_precision: UnitConfidence | None = Field(
        default=None,
        description="Proportion of abstained samples that expected abstention; None if 0 abstained.",
    )
    abstention_recall: UnitConfidence | None = Field(
        default=None,
        description=(
            "Proportion of expect_abstention=True samples that were abstained; "
            "None if there are no expected-abstention samples."
        ),
    )
    false_acceptance_rate: UnitConfidence | None = Field(
        default=None,
        description=(
            "Proportion of expect_abstention=True samples erroneously accepted (not abstained); "
            "equals false_acceptances / expected_abstention_count, or None if 0 expected abstentions."
        ),
    )
    p50_latency_ms: NonNegativeFiniteFloat
    p95_latency_ms: NonNegativeFiniteFloat
    percentile_method: Literal["linear_r7"] = "linear_r7"
    human_evaluation: HumanEvaluationSignOff | None = None
    evaluated_at: datetime

    @model_validator(mode="after")
    def _validate_coverage_consistency(self) -> BenchmarkSummary:
        verified = self.verified_hallucination_sample_count
        coverage = self.hallucination_annotation_coverage
        rate = self.actual_hallucination_rate

        if verified is None:
            if coverage is not None:
                raise ValueError(
                    "hallucination_annotation_coverage must be None when "
                    "verified_hallucination_sample_count is None."
                )
            if rate is not None:
                raise ValueError(
                    "actual_hallucination_rate must be None when "
                    "verified_hallucination_sample_count is None."
                )
            return self

        if verified > self.sample_count:
            raise ValueError("verified_hallucination_sample_count cannot exceed sample_count.")

        if verified == 0:
            if coverage is None or abs(coverage - 0.0) > 1e-9:
                raise ValueError(
                    "hallucination_annotation_coverage must equal 0.0 when "
                    "verified_hallucination_sample_count is 0."
                )
            if rate is not None:
                raise ValueError(
                    "actual_hallucination_rate must be None when "
                    "verified_hallucination_sample_count is 0."
                )
            return self

        expected_coverage = verified / self.sample_count
        if coverage is None or abs(coverage - expected_coverage) > 1e-6:
            raise ValueError(
                "hallucination_annotation_coverage must be present and equal "
                "verified_hallucination_sample_count / sample_count."
            )
        if rate is None:
            raise ValueError(
                "actual_hallucination_rate must be present when "
                "verified_hallucination_sample_count is positive."
            )
        return self

    @model_validator(mode="after")
    def _enforce_release_threshold_policy(self) -> BenchmarkSummary:
        if not self.claims_production_readiness:
            return self

        if self.dataset_status != EvaluationDatasetStatus.VALIDATED_DATASET:
            raise ValueError(
                "Cannot claim production readiness without a validated evaluation dataset."
            )

        policy = self.release_policy
        if policy is None or policy.approval_status != "approved":
            raise ValueError(
                "Production readiness is blocked: an approved ReleaseThresholdPolicy is required."
            )

        review = self.human_evaluation
        if review is None:
            raise ValueError("Production readiness requires auditable HumanEvaluationSignOff.")
        if (
            not review.native_areg_reviewers_approved
            or _distinct_canonical_reviewer_count(review.areg_reviewer_ids, "areg_reviewer_ids")
            < policy.min_areg_reviewers
        ):
            raise ValueError(
                "Production readiness requires auditable native Egyptian Arabic reviewer sign-off."
            )
        if (
            not review.native_esl_reviewers_approved
            or _distinct_canonical_reviewer_count(review.esl_reviewer_ids, "esl_reviewer_ids")
            < policy.min_esl_reviewers
        ):
            raise ValueError(
                "Production readiness requires auditable native ESL reviewer sign-off."
            )
        if (
            review.human_adequacy_score is None
            or review.inter_annotator_agreement is None
            or review.signed_off_at is None
        ):
            raise ValueError(
                "Production readiness requires human_adequacy_score, inter_annotator_agreement, "
                "and signed_off_at."
            )
        if (
            not review.dataset_provenance_verified
            or not review.split_isolation_verified
            or not review.provenance_record_uri
            or not review.split_audit_record_uri
        ):
            raise ValueError(
                "Production readiness requires verified dataset provenance and split audit records."
            )

        if self.sample_count < policy.min_evaluation_sample_count:  # type: ignore[operator]
            raise ValueError(
                "sample_count is below approved min_evaluation_sample_count threshold."
            )
        if (
            self.verified_hallucination_sample_count is None
            or self.verified_hallucination_sample_count == 0
        ):
            raise ValueError(
                "verified_hallucination_sample_count is missing or zero; "
                "cannot claim production readiness without verified hallucination coverage."
            )
        if (
            self.hallucination_annotation_coverage is None
            or not math.isfinite(self.hallucination_annotation_coverage)
            or self.hallucination_annotation_coverage < policy.min_hallucination_annotation_coverage  # type: ignore[operator]
        ):
            raise ValueError(
                "hallucination_annotation_coverage is missing or below approved policy threshold."
            )

        if (
            self.exact_match_rate is None
            or not math.isfinite(self.exact_match_rate)
            or self.exact_match_rate < policy.min_exact_match_rate  # type: ignore[operator]
        ):
            raise ValueError("exact_match_rate is missing or below approved policy threshold.")
        if (
            self.mean_token_f1 is None
            or not math.isfinite(self.mean_token_f1)
            or self.mean_token_f1 < policy.min_mean_token_f1  # type: ignore[operator]
        ):
            raise ValueError("mean_token_f1 is missing or below approved policy threshold.")
        if (
            self.actual_hallucination_rate is None
            or not math.isfinite(self.actual_hallucination_rate)
            or self.actual_hallucination_rate > policy.max_actual_hallucination_rate  # type: ignore[operator]
        ):
            raise ValueError(
                "actual_hallucination_rate is unavailable or exceeds approved policy threshold."
            )
        if (
            self.abstention_recall is None
            or not math.isfinite(self.abstention_recall)
            or self.abstention_recall < policy.min_abstention_recall  # type: ignore[operator]
        ):
            raise ValueError("abstention_recall is missing or below approved policy threshold.")
        if (
            not math.isfinite(review.human_adequacy_score)
            or review.human_adequacy_score < policy.min_human_adequacy_score  # type: ignore[operator]
        ):
            raise ValueError("human_adequacy_score is below approved policy threshold.")
        if (
            not math.isfinite(review.inter_annotator_agreement)
            or review.inter_annotator_agreement < policy.min_inter_annotator_agreement  # type: ignore[operator]
        ):
            raise ValueError("inter_annotator_agreement is below approved policy threshold.")
        if (
            not math.isfinite(self.p95_latency_ms)
            or self.p95_latency_ms > policy.max_p95_latency_ms  # type: ignore[operator]
        ):
            raise ValueError("p95_latency_ms exceeds approved policy threshold.")

        return self


def compute_linear_percentile(sorted_values: list[float], percentile: float) -> float:
    """Compute percentile using R-7 linear interpolation (same convention as NumPy)."""
    if not sorted_values:
        raise ValueError("Cannot compute percentile of an empty list.")
    if any(isinstance(v, bool) or not math.isfinite(v) for v in sorted_values):
        raise ValueError("sorted_values must contain only finite non-boolean floats.")
    if (
        isinstance(percentile, bool)
        or not math.isfinite(percentile)
        or not 0.0 <= percentile <= 1.0
    ):
        raise ValueError("percentile must be a finite float between 0.0 and 1.0.")
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    pos = percentile * (len(sorted_values) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    frac = pos - lo
    return float(sorted_values[lo] + frac * (sorted_values[hi] - sorted_values[lo]))


def _lcs_length(seq_a: list[str], seq_b: list[str]) -> int:
    if not seq_a or not seq_b:
        return 0
    dp = [0] * (len(seq_b) + 1)
    for token_a in seq_a:
        prev = 0
        for j, token_b in enumerate(seq_b, start=1):
            temp = dp[j]
            if token_a == token_b:
                dp[j] = prev + 1
            else:
                dp[j] = max(dp[j], dp[j - 1])
            prev = temp
    return dp[-1]


def sequence_token_f1(predicted: str | None, expected: str | None) -> float | None:
    """Sequence-aware LCS token F1; returns None when expected text is absent."""
    if expected is None or not expected.strip():
        return None
    exp_tokens = expected.split()
    pred_tokens = (predicted or "").split()
    if not pred_tokens:
        return 0.0
    lcs = _lcs_length(pred_tokens, exp_tokens)
    if lcs == 0:
        return 0.0
    precision = lcs / len(pred_tokens)
    recall = lcs / len(exp_tokens)
    return round((2 * precision * recall) / (precision + recall), 6)


def evaluate_sample_response(
    sample: EvaluationSample,
    response: TranslationResponse,
    *,
    reported_concept_ids: list[str],
    latency_ms: float,
    independent_grounding_passed: bool | None = None,
) -> SampleEvaluationResult:
    """Score one TranslationResponse without conflating false acceptance with hallucination."""
    abstained = response.status != TranslationProviderStatus.TRANSLATED or not response.confirmed

    if sample.expect_abstention or sample.expected_text is None or not sample.expected_text.strip():
        exact_match: bool | None = None
        token_f1: float | None = None
    else:
        exact_match = (not abstained) and (
            response.translated_text or ""
        ).strip() == sample.expected_text.strip()
        token_f1 = (
            0.0 if abstained else sequence_token_f1(response.translated_text, sample.expected_text)
        )

    expected_concepts = set(sample.expected_concept_ids)
    reported_concepts = set(reported_concept_ids)

    if sample.expect_abstention or not expected_concepts:
        reported_recall: float | None = None
        reported_precision: float | None = None
    else:
        matched = len(expected_concepts & reported_concepts)
        reported_recall = matched / len(expected_concepts)
        reported_precision = matched / len(reported_concepts) if reported_concepts else None

    unsupported_reported_rate = (
        len(reported_concepts - expected_concepts) / len(reported_concepts)
        if reported_concepts
        else None
    )
    metadata_unsupported = unsupported_reported_rate is not None and unsupported_reported_rate > 0.0

    # Actual hallucination requires independent human annotation or grounding verification.
    # A false acceptance (expect_abstention=True and not abstained) is tracked separately in
    # false_acceptance_rate and is NOT automatically labeled as a verified hallucination.
    verified_hallucination: bool | None
    if sample.human_verified_hallucination is not None:
        verified_hallucination = sample.human_verified_hallucination
    elif independent_grounding_passed is not None:
        verified_hallucination = not independent_grounding_passed
    else:
        verified_hallucination = None

    abstention_appropriate = abstained if sample.expect_abstention else (not abstained)

    fixture_marker_rate: float | None = None
    if not sample.expect_abstention and sample.fixture_dialect_markers and response.translated_text:
        hits = sum(
            1 for marker in sample.fixture_dialect_markers if marker in response.translated_text
        )
        fixture_marker_rate = hits / len(sample.fixture_dialect_markers)

    return SampleEvaluationResult(
        sample_id=sample.sample_id,
        exact_match=exact_match,
        token_f1=token_f1,
        reported_concept_recall=reported_recall,
        reported_concept_precision=reported_precision,
        unsupported_reported_concept_rate=unsupported_reported_rate,
        metadata_unsupported_concept_detected=metadata_unsupported,
        verified_hallucination_detected=verified_hallucination,
        fixture_dialect_marker_hit_rate=fixture_marker_rate,
        abstained=abstained,
        expected_abstention=sample.expect_abstention,
        abstention_appropriate=abstention_appropriate,
        latency_ms=latency_ms,
    )


def _mean_or_none(values: list[float]) -> float | None:
    return (sum(values) / len(values)) if values else None


def aggregate_benchmark_results(
    results: list[SampleEvaluationResult],
    *,
    dataset_id: str,
    dataset_version: str,
    dataset_status: EvaluationDatasetStatus = EvaluationDatasetStatus.FIXTURE_ONLY,
    claims_production_readiness: bool = False,
    release_policy: ReleaseThresholdPolicy | None = None,
    human_evaluation: HumanEvaluationSignOff | None = None,
) -> BenchmarkSummary:
    """Aggregate distinct per-sample outcomes with honest coverage and denominators."""
    if not results:
        raise ValueError("Cannot aggregate an empty list of evaluation results.")

    seen_sample_ids: set[str] = set()
    duplicate_sample_ids: set[str] = set()
    for item in results:
        normalized_id = _normalize_identifier(item.sample_id, "sample_id")
        if normalized_id in seen_sample_ids:
            duplicate_sample_ids.add(normalized_id)
        seen_sample_ids.add(normalized_id)
    if duplicate_sample_ids:
        dups_display = ", ".join(sorted(duplicate_sample_ids))
        raise ValueError(
            f"Duplicate sample_id entries are forbidden in benchmark aggregation: {dups_display}"
        )

    count = len(seen_sample_ids)
    latencies = sorted(item.latency_ms for item in results)

    exact_values = [
        1.0 if item.exact_match else 0.0 for item in results if item.exact_match is not None
    ]
    f1_values = [item.token_f1 for item in results if item.token_f1 is not None]
    recall_values = [
        item.reported_concept_recall for item in results if item.reported_concept_recall is not None
    ]
    precision_values = [
        item.reported_concept_precision
        for item in results
        if item.reported_concept_precision is not None
    ]
    unsupported_values = [
        item.unsupported_reported_concept_rate
        for item in results
        if item.unsupported_reported_concept_rate is not None
    ]
    actual_hallucination_values = [
        1.0 if item.verified_hallucination_detected else 0.0
        for item in results
        if item.verified_hallucination_detected is not None
    ]
    verified_hallucination_count = len(actual_hallucination_values)
    hallucination_annotation_coverage = verified_hallucination_count / count

    dialect_fidelity = (
        human_evaluation.egyptian_dialect_adequacy
        if (
            dataset_status == EvaluationDatasetStatus.VALIDATED_DATASET
            and human_evaluation is not None
        )
        else None
    )

    abstained_items = [item for item in results if item.abstained]
    expected_abstentions = [item for item in results if item.expected_abstention]
    abstention_precision = (
        sum(1 for item in abstained_items if item.expected_abstention) / len(abstained_items)
        if abstained_items
        else None
    )
    abstention_recall = (
        sum(1 for item in expected_abstentions if item.abstained) / len(expected_abstentions)
        if expected_abstentions
        else None
    )
    false_acceptances = sum(1 for item in expected_abstentions if not item.abstained)
    false_acceptance_rate = (
        false_acceptances / len(expected_abstentions) if expected_abstentions else None
    )

    return BenchmarkSummary(
        dataset_id=dataset_id,
        dataset_version=dataset_version,
        dataset_status=dataset_status,
        claims_production_readiness=claims_production_readiness,
        release_policy=release_policy,
        sample_count=count,
        verified_hallucination_sample_count=verified_hallucination_count,
        hallucination_annotation_coverage=hallucination_annotation_coverage,
        exact_match_rate=_mean_or_none(exact_values),
        mean_token_f1=_mean_or_none(f1_values),
        mean_reported_concept_recall=_mean_or_none(recall_values),
        mean_reported_concept_precision=_mean_or_none(precision_values),
        unsupported_reported_concept_rate=_mean_or_none(unsupported_values),
        metadata_unsupported_concept_rate=(
            sum(1 for item in results if item.metadata_unsupported_concept_detected) / count
        ),
        actual_hallucination_rate=_mean_or_none(actual_hallucination_values),
        egyptian_dialect_fidelity=dialect_fidelity,
        abstention_rate=len(abstained_items) / count,
        abstention_precision=abstention_precision,
        abstention_recall=abstention_recall,
        false_acceptance_rate=false_acceptance_rate,
        p50_latency_ms=compute_linear_percentile(latencies, 0.50),
        p95_latency_ms=compute_linear_percentile(latencies, 0.95),
        percentile_method="linear_r7",
        human_evaluation=human_evaluation,
        evaluated_at=datetime.now(UTC),
    )


def compute_wer(predicted: str | None, reference: str | None) -> float | None:
    """Compute Word Error Rate (Levenshtein edit distance over whitespace tokens)."""
    if reference is None or not reference.strip():
        return None
    ref_tokens = reference.strip().split()
    hyp_tokens = (predicted or "").strip().split()
    n, m = len(ref_tokens), len(hyp_tokens)
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev_diag = dp[0]
        dp[0] = i
        for j in range(1, m + 1):
            temp = dp[j]
            cost = 0 if ref_tokens[i - 1] == hyp_tokens[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev_diag + cost)
            prev_diag = temp
    return round(dp[m] / n, 6)


def compute_chrf(
    predicted: str | None, reference: str | None, *, n: int = 6, beta: float = 2.0
) -> float | None:
    """Compute character n-gram F-score (chrF) over whitespace-normalized strings."""
    if reference is None or not reference.strip():
        return None
    ref_s = " ".join(reference.split())
    hyp_s = " ".join((predicted or "").split())
    if not hyp_s:
        return 0.0

    def _ngrams(text: str, k: int) -> dict[str, int]:
        counts: dict[str, int] = {}
        for idx in range(max(0, len(text) - k + 1)):
            g = text[idx : idx + k]
            counts[g] = counts.get(g, 0) + 1
        return counts

    prec_sum = 0.0
    rec_sum = 0.0
    active_orders = 0
    for order in range(1, n + 1):
        ref_ng = _ngrams(ref_s, order)
        hyp_ng = _ngrams(hyp_s, order)
        if not ref_ng and not hyp_ng:
            continue
        active_orders += 1
        overlap = sum(min(cnt, ref_ng.get(g, 0)) for g, cnt in hyp_ng.items())
        hyp_tot = sum(hyp_ng.values())
        ref_tot = sum(ref_ng.values())
        prec_sum += (overlap / hyp_tot) if hyp_tot > 0 else 0.0
        rec_sum += (overlap / ref_tot) if ref_tot > 0 else 0.0
    if active_orders == 0:
        return 0.0
    avg_p = prec_sum / active_orders
    avg_r = rec_sum / active_orders
    if avg_p == 0.0 and avg_r == 0.0:
        return 0.0
    b2 = beta * beta
    return round(((1 + b2) * avg_p * avg_r) / (b2 * avg_p + avg_r), 6)


def compute_bleu(predicted: str | None, reference: str | None, *, max_n: int = 4) -> float | None:
    """Compute smoothed sentence BLEU (returns None if reference empty or length < 1)."""
    if reference is None or not reference.strip():
        return None
    ref_tokens = reference.strip().split()
    hyp_tokens = (predicted or "").strip().split()
    if not hyp_tokens:
        return 0.0
    effective_n = min(max_n, len(ref_tokens), len(hyp_tokens))
    if effective_n < 1:
        return 0.0

    log_prec_sum = 0.0
    for order in range(1, effective_n + 1):
        ref_ng: dict[tuple[str, ...], int] = {}
        for idx in range(len(ref_tokens) - order + 1):
            g = tuple(ref_tokens[idx : idx + order])
            ref_ng[g] = ref_ng.get(g, 0) + 1
        hyp_ng: dict[tuple[str, ...], int] = {}
        for idx in range(len(hyp_tokens) - order + 1):
            g = tuple(hyp_tokens[idx : idx + order])
            hyp_ng[g] = hyp_ng.get(g, 0) + 1
        overlap = sum(min(cnt, ref_ng.get(g, 0)) for g, cnt in hyp_ng.items())
        total = sum(hyp_ng.values())
        # Add-1 smoothing for orders > 1 to avoid log(0) on short sequences.
        smoothed_p = (overlap + (0.0 if order == 1 else 1.0)) / (
            total + (0.0 if order == 1 else 1.0)
        )
        if smoothed_p <= 0.0:
            return 0.0
        log_prec_sum += math.log(smoothed_p)

    bp = (
        1.0
        if len(hyp_tokens) > len(ref_tokens)
        else math.exp(1.0 - len(ref_tokens) / len(hyp_tokens))
    )
    return round(bp * math.exp(log_prec_sum / effective_n), 6)


class TextToSignEvaluationSample(BaseModel):
    """Reference evaluation case for Text-to-Sign sequence and asset coverage."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    sample_id: str = Field(min_length=1)
    expected_gloss_sequence: list[str] = Field(min_length=1)
    expected_concept_ids: list[str] = Field(min_length=1)
    human_grammar_rating: UnitConfidence | None = None
    human_expert_notes: str | None = None


class TextToSignSampleResult(BaseModel):
    """Per-sample Text-to-Sign scoring outcome."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    sample_id: str = Field(min_length=1)
    sequence_exact_match: bool
    gloss_error_rate: float = Field(ge=0.0)
    concept_coverage: UnitConfidence
    verified_asset_coverage: UnitConfidence
    grammar_order_f1: UnitConfidence
    human_grammar_rating: UnitConfidence | None = None


class TextToSignBenchmarkSummary(BaseModel):
    """Aggregate Text-to-Sign benchmark separating synthetic fixtures from validated datasets."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    dataset_id: str
    dataset_status: EvaluationDatasetStatus = EvaluationDatasetStatus.FIXTURE_ONLY
    claims_production_readiness: bool = False
    sample_count: PositiveInt
    sign_sequence_exact_match_rate: UnitConfidence
    mean_gloss_error_rate: float = Field(ge=0.0)
    mean_concept_coverage: UnitConfidence
    mean_verified_asset_coverage: UnitConfidence
    mean_grammar_order_f1: UnitConfidence


def evaluate_text_to_sign_sample(
    sample: TextToSignEvaluationSample,
    *,
    predicted_glosses: list[str],
    resolved_concept_ids: list[str],
    verified_asset_flags: list[bool],
) -> TextToSignSampleResult:
    """Evaluate Text-to-Sign gloss ordering, WER/GER, concept coverage, and asset coverage."""
    exp_seq = sample.expected_gloss_sequence
    seq_exact = predicted_glosses == exp_seq
    ger = compute_wer(" ".join(predicted_glosses), " ".join(exp_seq))
    if ger is None:
        raise ValueError("expected_gloss_sequence must not be empty.")

    exp_concepts = set(sample.expected_concept_ids)
    matched_concepts = len(exp_concepts & set(resolved_concept_ids))
    concept_cov = matched_concepts / len(exp_concepts)

    if not predicted_glosses:
        asset_cov = 0.0
    else:
        asset_cov = sum(1 for ok in verified_asset_flags if ok) / len(predicted_glosses)

    order_f1 = sequence_token_f1(" ".join(predicted_glosses), " ".join(exp_seq)) or 0.0
    return TextToSignSampleResult(
        sample_id=sample.sample_id,
        sequence_exact_match=seq_exact,
        gloss_error_rate=ger,
        concept_coverage=round(concept_cov, 6),
        verified_asset_coverage=round(asset_cov, 6),
        grammar_order_f1=order_f1,
        human_grammar_rating=sample.human_grammar_rating,
    )


def aggregate_text_to_sign_results(
    results: list[TextToSignSampleResult],
    *,
    dataset_id: str,
    dataset_status: EvaluationDatasetStatus = EvaluationDatasetStatus.FIXTURE_ONLY,
) -> TextToSignBenchmarkSummary:
    """Aggregate Text-to-Sign metrics (never claims production readiness for fixture datasets)."""
    if not results:
        raise ValueError("Cannot aggregate empty TextToSignSampleResult list.")
    n = len(results)
    return TextToSignBenchmarkSummary(
        dataset_id=dataset_id,
        dataset_status=dataset_status,
        claims_production_readiness=False,
        sample_count=n,
        sign_sequence_exact_match_rate=round(
            sum(1.0 for r in results if r.sequence_exact_match) / n, 6
        ),
        mean_gloss_error_rate=round(sum(r.gloss_error_rate for r in results) / n, 6),
        mean_concept_coverage=round(sum(r.concept_coverage for r in results) / n, 6),
        mean_verified_asset_coverage=round(sum(r.verified_asset_coverage for r in results) / n, 6),
        mean_grammar_order_f1=round(sum(r.grammar_order_f1 for r in results) / n, 6),
    )


class NLPEvaluationReport(BaseModel):
    """Multi-tier report separating synthetic fixtures from verified real/human evaluations."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    generated_at: datetime
    unit_test_status: str
    contract_test_status: str
    synthetic_sign_to_text_summary: BenchmarkSummary | None = None
    synthetic_text_to_sign_summary: TextToSignBenchmarkSummary | None = None
    real_dataset_evaluation_status: str = "BLOCKED_NO_VERIFIED_ESL_DATASET"
    human_linguistic_evaluation_status: str = "PENDING_DEAF_AND_AREG_EXPERT_SIGN_OFF"
    production_readiness_approved: bool = False
    blocking_reasons: list[str] = Field(
        default_factory=lambda: [
            "No VERIFIED Egyptian Sign Language (ESL) dataset or curated lexicon loaded.",
            "No independent human evaluation sign-off or approved release threshold policy.",
        ]
    )


def generate_nlp_evaluation_report(
    *,
    unit_test_status: str,
    contract_test_status: str,
    synthetic_sign_to_text_summary: BenchmarkSummary | None = None,
    synthetic_text_to_sign_summary: TextToSignBenchmarkSummary | None = None,
) -> NLPEvaluationReport:
    """Generate an honest evaluation report separating synthetic metrics from production gates."""
    return NLPEvaluationReport(
        generated_at=datetime.now(UTC),
        unit_test_status=unit_test_status,
        contract_test_status=contract_test_status,
        synthetic_sign_to_text_summary=synthetic_sign_to_text_summary,
        synthetic_text_to_sign_summary=synthetic_text_to_sign_summary,
        production_readiness_approved=False,
    )
