# KArSL verification delta — 2026-12-06

Baseline: SIGNOVA-karsl (2).zip. This package adds evidence and review status only; it does not overwrite any original file or approve labels or mappings.

## New evidence
- Existing identity sample: 12 records. New adjudication register: 61 records, with 0 overlapping video IDs. All 61 decisions remain pending. The original sample remains intact.
- Direct overlays: 8 videos, 24 sampled frames; expected and assigned paths differ in 24 rows. Frame indices differ in 11 rows across 6 videos. These are diagnostic flags, not confirmed mapping errors; expected filenames are not verified ground truth. All 8 decisions remain pending.
- Frame count: 1 discrepant record in the 61-case register (KARSL_025046, 41 vs 40). Cause unresolved.
- Landmark visibility: 12 diagnostic records; 11 have zero pose-only percentage. Visibility agreement alone does not establish recording identity.
- Label review: 68 records, 33 preliminary Class 5 recommendations, 33 Class 7 recommendations, 2 insufficient evidence. All require approval. These are existing cases with added preliminary findings, not new cases or verified labels.
- Class register: 502 existing classes; 50 have preliminary external audit findings, 452 have no external audit result, 502 remain pending expert approval; class mappings for 27 and 28 are absent in the supplied enriched manifest. Only new audit fields and pending lists are included; no original register is replaced.

## Evaluation
Saved probability arrays were checked and metrics recomputed for 3 folds, 502 output classes, 75,392 total rows. Unweighted fold means: accuracy 0.732401, macro-F1 0.707282, top-5 0.895163. This is not an independent training replay or proof of the source mapping. Original LOSO results are preserved. The JSON contains only recomputed metrics, not the unavailable original feature-run JSON.

## Remaining work
1. Resolve or explicitly retain inconclusive decisions for the 8 overlays and 61 identity cases using appropriate source evidence.
2. Resolve frame alignment cause independently of mapping identity.
3. Review/approve the 68 label cases, the 50 priority-class findings, the other 452 classes and the two missing mappings. Semantic approval requires appropriate linguistic evidence.
4. Keep mapping status candidate/unverified until supported. No labels were changed.

## Integration
Extract at the root of the existing branch; all paths are additive. Raw probabilities and images are not bundled. Keep original direct overlay images, contact sheets and probability arrays privately as supporting evidence; check redistribution permission before publishing. The old ZIP contains the 502-class register, but not the 502 contact-sheet JPGs. This package does not claim those images were committed.
