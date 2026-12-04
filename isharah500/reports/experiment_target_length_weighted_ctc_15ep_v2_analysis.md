# Experiment 1 v2: target-length-weighted CTC SI dev analysis

## Scope and status

This report analyzes the saved v2 training history and compares it with the
corrected frozen epoch-15 hand-centric baseline on SI Dev. It does not access
SI Test, retrain, modify checkpoints, or overwrite existing reports.

The v2 checkpoint directory is:

```text
checkpoints/experiments/si_target_length_weighted_ctc_15ep_v2/
```

The training history is complete for 15 epochs. Per-sample v2 predictions were
not saved, so v2 edit-operation counts, blank fraction, mean predicted length,
and target-length deletion buckets are pending a separate dev-only inference
pass. No values are fabricated in this report.

## Epoch selection

The lowest recorded SI Dev GER is at epoch 15:

| Epoch | Dev CTC loss | Dev GER | Dev Exact Match |
|---:|---:|---:|---:|
| 12 | 3.414066 | 0.773161 | 0.020 |
| 13 | 3.455839 | 0.762178 | 0.018 |
| 14 | 3.312348 | 0.752627 | 0.030 |
| **15** | **3.295531** | **0.747373** | **0.024** |

The validation CTC loss is also lowest at epoch 15. The selected checkpoint is:

```text
checkpoints/experiments/si_target_length_weighted_ctc_15ep_v2/isharah500_si_best.pt
```

The v2 training history recorded `best_validation_ctc_loss = 3.295530597368876`
at epoch 15.

## Comparison with the frozen baseline

The baseline values use the corrected independent SI Dev error analysis. The
historical baseline training-history Exact Match of `0.28` is excluded because
it predates the canonical metric correction.

| Metric | Frozen hand-centric epoch 15 | Weighted v2 epoch 15 | Difference |
|---|---:|---:|---:|
| SI Dev samples | 500 | 500 | 0 |
| CTC loss | 3.033526 standard CTC | 3.295531 weighted objective | Not directly comparable |
| GER | **0.713467** | **0.747373** | **+0.033906** |
| Exact Match | **0.070** corrected | **0.024** | **-0.046** |
| Substitutions | 840 | Pending dev inference | Pending |
| Deletions | 618 | Pending dev inference | Pending |
| Insertions | 36 | Pending dev inference | Pending |
| Blank argmax fraction | 0.9893 prior diagnostic | Pending dev inference | Pending |
| Mean predicted length | 3.024 | Pending dev inference | Pending |

The weighted run is worse on the available primary SI Dev metrics: GER is
higher and Exact Match is lower. The weighted CTC loss value is not compared
as a raw number because it uses a different objective.

## Target-length deletion question

The frozen baseline has deletion-heavy long-target behavior. In the corrected
baseline report, targets with length five or greater account for approximately
71% of deletions, with deletion rates rising to `0.339`, `0.484`, `0.533`, and
`0.625` for target lengths 5, 6, 7, and 8 respectively.

The v2 history does not contain alignments or target-length groups. Therefore,
whether weighting reduced deletions for targets of length five or greater is
not yet established. The required comparison must use the canonical
`analyze_si_errors.py` output for the v2 checkpoint and compare its
`by_target_length` deletion counts and rates with:

```text
reports/si_error_analysis_epoch15_corrected.json
```

## Dev-only analysis commands

Run from the Windows project root. These commands use SI train vocabulary and
SI Dev only. They write new experiment-specific files and do not overwrite
existing reports.

Generate canonical alignment metrics and target-length groups:

```powershell
& "python" .\isharah500\src\analyze_si_errors.py --project-root "." --data-root "<DATA_ROOT>" --checkpoint ".\isharah500\checkpoints\experiments\si_target_length_weighted_ctc_15ep_v2\isharah500_si_best.pt" --json-report ".\isharah500\reports\si_error_analysis_target_length_weighted_ctc_15ep_v2.json" --markdown-report ".\isharah500\reports\si_error_analysis_target_length_weighted_ctc_15ep_v2.md" --device cuda --batch-size 8
```

Generate blank fraction, prediction-length distribution, and examples using
the existing SI Dev checkpoint diagnostic:

```powershell
& "python" .\isharah500\src\diagnose_si_checkpoint.py --project-root "." --data-root "<DATA_ROOT>" --checkpoint ".\isharah500\checkpoints\experiments\si_target_length_weighted_ctc_15ep_v2\isharah500_si_best.pt" --device cuda --batch-size 8 > .\isharah500\reports\diagnose_target_length_weighted_ctc_15ep_v2.json
```

The diagnostic output should be reviewed together with the canonical error
analysis. The redirect target is new and must not replace the frozen baseline
diagnostic or any SI Test report.

## Recommendation

**Reject v2 as the current candidate based on available SI Dev evidence.** It
has higher GER (`0.747373` versus `0.713467`) and lower corrected Exact Match
(`0.024` versus `0.07`) than the frozen baseline. Complete the dev-only
alignment and blank analysis for scientific diagnosis, but do not retain v2
as the selected model unless a review identifies a reporting inconsistency.

The frozen epoch-15 hand-centric checkpoint remains the baseline. SI Test must
not be rerun or used to reconsider this recommendation.
