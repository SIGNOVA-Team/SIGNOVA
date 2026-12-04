# SLI Research Experiments

This directory contains the original research scripts
used during SIGNOVA model development.

## Experiments

- Sentence correction.
- Exact CTC decoding.
- Temporal test-time augmentation.
- Fine-tuning data selection and preparation.
- Selective fine-tuning.
- Head-only fine-tuning.
- Final evaluation.

## Environment Variables

SIGNOVA_DATA_ROOT: Local Isharah-500 data directory.

SIGNOVA_POSE_ROOT: Local extracted pose experiment directory.

## Notes

These are archived research scripts, not production
inference entry points.

Some scripts require additional upstream SLI code,
model weights, extracted features and experiment assets.

Raw data and checkpoints are not distributed here.

For final inference, use isharah500/sli_recognition.
