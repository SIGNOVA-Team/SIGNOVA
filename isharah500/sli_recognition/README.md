# SIGNOVA — Isharah-500 Recognition

Continuous Saudi Sign Language Recognition.

## Architecture

Video → MediaPipe Holistic V2 → SF1 Features → SLI Phone V1 → Exact CTC + Temporal TTA → Arabic Gloss Prediction.

## Installation

Python 3.12 is recommended.

`python -m pip install -r isharah500/sli_recognition/requirements.txt`

## Download Model

`python -m isharah500.sli_recognition.download_model`

## Usage

```python
from isharah500.sli_recognition.signova_recognizer import SignovaRecognizer

model = SignovaRecognizer(mode="tta")
result = model.predict_video("video.mp4")
print(result["text"])
```

## Evaluation Results

| Dataset | Samples | Accuracy | GER |
|---|---:|---:|---:|
| Development | 71 | 73.24% | 22.62% |
| Final Test | 40 | 67.50% | 26.67% |

## Contributions

- Isharah-500 data preparation.
- Original BiGRU-CTC baseline.
- Hand tracking improvements.
- Holistic landmark extraction.
- Exact CTC sentence scoring.
- Temporal test-time augmentation.
- Fine-tuning experiments.
- Evaluation and integration testing.

Original pretrained weights were retained because fine-tuning did not improve validation performance.

## Limitations

- Supports 490 known sentences in constrained mode.
- Final evaluation includes 40 samples.
- Original pretrained training overlap is not fully verified.
- Average processing time: 24.86 seconds per sample.
- Research prototype, not real-time.
- CTC scores are not calibrated confidence values.
- Frame-folder evaluation assumes 30 FPS.

## Attribution

- Model: https://huggingface.co/DF-Team/sli-sentences
- Source code: https://github.com/Digital-Fingers-Team/sli-ai
- Dataset: https://snalyami.github.io/Isharah_CSLR/

Model weights: CC BY-NC-SA 4.0.

Third-party code and dataset terms must be respected.
