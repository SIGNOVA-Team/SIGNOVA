# KArSL Verification Delta Report

Generated: 2026-12-06T01:53:20.977794+00:00

## Scope

This is an additive update to the existing KArSL branch. Original branch files and historical reports were preserved. No model training or data-split regeneration was performed.

## Identity review

- Identity cases carried forward: 61
- Cases still pending or undecided: 61
- Frame-count discrepancies in the 61-case register: 1
- The register is evidence for review, not a claim of human approval.

## Direct Pose / Video diagnostics

- Videos reviewed by direct overlay audit: 8
- Sampled frame comparisons: 24
- Videos flagged as mapping candidates due to expected/assigned pose path mismatch: 8
- Frame-index mismatch rows: 11
- Path/frame discrepancies are diagnostic flags and do not independently prove a wrong identity.

## Landmark visibility

- Diagnostic samples: 12
- Original per-sample and body/hand visibility percentages are preserved in `landmark_visibility_diagnostic.csv`.

## Label review

- Manual visual label cases: 68
- Cases with pending/unapproved status indicators: 68
- Recommendations and visual assessments are preserved as supplied; they are not promoted to approved labels.

## 502-class coverage

- Manifest rows: 502
- Unique classes: 502
- Rows flagged with contact-sheet availability: 502
- Rows without an explicit `APPROVED` expert approval value: 502
- Mapping status distribution is provided separately.

## LOSO evaluation

Metrics were recomputed from the saved `fold_probs.npz` probability arrays. This is a metric recomputation, not a fresh training replay.

| Test signer | Samples | Accuracy | Macro-F1 | Top-5 |
|---|---:|---:|---:|---:|
| 1 | 25106 | 0.768940 | 0.745570 | 0.920497 |
| 2 | 25254 | 0.669914 | 0.642714 | 0.854478 |
| 3 | 25032 | 0.758349 | 0.733561 | 0.910515 |

Mean Accuracy: 0.732401

Mean Macro-F1: 0.707282

Mean Top-5: 0.895163

## Files added

- 61-case identity register and discrepancy queue
- 8-video direct overlay diagnostic and 24-frame source audit
- Frame alignment discrepancy queue
- Mapping candidate review queue
- Landmark visibility raw diagnostic and summary
- 68-case manual visual review log and status summary
- 502-class external-audit manifest and mapping status summary
- Direct overlay source ZIP and 502 contact-sheet source ZIP
- Recomputed LOSO metrics JSON in `karsl/ml/reports`

## Final status

Automated evidence integration: COMPLETE.

Human identity adjudication: PENDING where no explicit reviewer decision exists.

Semantic label approval: PENDING where expert approval is not recorded.

502-class expert approval: PENDING where explicit approval is absent.

No pending decision has been silently converted into an approval.
