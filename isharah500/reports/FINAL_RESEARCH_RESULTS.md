# SIGNOVA - Isharah-500 Final Research Results

## Model Comparison

| Model | Samples | Exact Match | GER |
|---|---:|---:|---:|
| Original BiGRU-CTC | 2000 | 4.10% | 77.14% |
| Double CoSign - Official Keypoints | 2000 | 69.65% | 18.09% |
| Double CoSign - Extracted Keypoints | 21 | 33.33% | 39.78% |
| SLI Greedy - Development | 21 | 42.86% | 27.96% |
| SLI + Sentence Correction | 21 | 66.67% | 22.58% |
| SLI + Exact CTC | 21 | 76.19% | 22.58% |
| SLI + CTC + TTA | 21 | 80.95% | 17.20% |
| SLI + CTC + TTA - Validation | 50 | 70.00% | 25.00% |
| SLI + CTC + TTA - Final Test | 40 | 67.50% | 26.67% |

Different evaluation subsets and extraction methods
prevent direct comparison of all rows.

## Fine-tuning Experiments

| Method | Validation Accuracy | GER |
|---|---:|---:|
| Original weights | 48.00% | 32.55% |
| Last two blocks + head, epoch 1 | 44.00% | 34.91% |
| Head only, epoch 1 | 48.00% | 33.02% |

Original pretrained weights were retained.

## Final Test

- Samples: 40
- Correct sentences: 27
- Exact Match: 67.50%
- GER: 26.67%
- Candidate coverage: 39/40
- Supported sentences: 490
- Mean processing time: 24.86 seconds/sample

## Limitations

- Known-sentence constrained recognition.
- Limited final evaluation subset.
- Pretrained training overlap is not fully verified.
- Frame-folder evaluation assumes 30 FPS.
- Research prototype, not real-time.

## Final Selection

SLI Phone V1 + MediaPipe Holistic V2
+ Exact CTC + Temporal TTA.
