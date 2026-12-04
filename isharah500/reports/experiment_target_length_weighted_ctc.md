# Experiment 1: target-length-weighted CTC loss

## Status

This document defines the controlled experiment. Training has not been run and
no result is claimed here. The frozen epoch-15 checkpoint and all historical
reports remain unchanged.

## Hypothesis

The SI dev error analysis shows that deletions increase sharply for target
sequences with five or more glosses. Standard CTC currently averages the
per-sample losses without explicitly increasing the contribution of longer
targets. Giving longer targets a bounded additional weight may improve their
alignment and reduce deletion errors without changing the BiGRU, vocabulary,
preprocessing, masks, or decoder.

## Weighting formula

For a batch with positive target lengths `L_i`, the optional weighted modes use:

```text
raw_i = min((L_i / mean(L)) ** p, cap)
weight_i = raw_i / mean(raw)
normalized_loss_i = unreduced_ctc_loss_i / L_i
loss = mean(weight_i * normalized_loss_i)
```

The strategies are:

- `none`: existing reduced PyTorch CTC loss, unchanged default.
- `linear`: `p = 1.0`.
- `sqrt`: `p = 0.5`.

The proposed first run uses `linear` with `cap = 2.0`. The cap is applied
before mean normalization, and the final weights have mean one so the overall
loss scale remains comparable to standard CTC. Dividing each unreduced loss by
`L_i` is required because PyTorch `CTCLoss(reduction="mean")` performs that
per-target-length normalization before averaging samples.

## Configuration

The new serialized training fields are:

```text
ctc_target_length_weighting=linear
ctc_target_length_weight_cap=2.0
```

The default configuration remains:

```text
ctc_target_length_weighting=none
```

The model architecture, input shape `(T, 2, 63)`, hand masks, target
tokenization, blank ID, preprocessing, optimizer, seed, batch size, and decoder
remain unchanged.

## Evaluation protocol

- Train on SI train only.
- Select the checkpoint using SI dev only.
- Use the same seed `42`, batch size `8`, learning rate `1e-3`, weight decay
  `1e-4`, gradient clipping `5.0`, CUDA device, hand-centric preprocessing,
  and 15-epoch budget as the frozen baseline.
- Write outputs to a new experiment directory.
- Do not inspect or evaluate SI test during tuning.

Record the following against the frozen SI dev baseline:

- CTC loss, GER, and Exact Match.
- Substitutions, deletions, and insertions.
- Mean predicted and target lengths.
- Blank frame fraction.
- GER, deletion rate, and prediction length for each target-length group,
  especially lengths 5 and above.

In weighted runs, the reported train/dev `ctc_loss` uses the weighted
objective and is therefore not directly comparable to the standard-CTC loss
number. GER, Exact Match, edit-operation counts, lengths, and blank fraction
remain the primary cross-run comparisons.

The experiment is promising only if deletion-heavy long-target groups improve
without a disproportionate increase in insertions or a regression in overall
SI dev GER.

## Resource and risk notes

The unreduced loss stores one scalar per sample and should have negligible VRAM
impact at batch size 8 on the Quadro P2000. The main risk is over-weighting
long or noisy transcripts, which is why the cap and separate SI dev criteria
are required. The SI test result is a frozen baseline and must not be used for
the weighting choice.
