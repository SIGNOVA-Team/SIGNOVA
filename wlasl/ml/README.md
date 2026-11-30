# WLASL – isolated ASL word recognition (keypoints + neural network)

Recognise **one American Sign Language word** from a short video. This is *isolated word recognition*
(like the KArSL-502 track, but ASL and WLASL vocabulary), not continuous sentence recognition and not
text-to-sign.

```
video -> MediaPipe Holistic keypoints -> trim + normalise (wlasl_preprocessing.py) -> Transformer / CNN / GRU
      -> top-k words with confidences
```

Data: [WLASL](https://github.com/dxli94/WLASL) v0.3, 100 / 300 / 1000 / 2000 most frequent words.
**License: C-UDA, academic and computational use only, no commercial use.** This folder holds metadata
links and code, never videos.

## Folder map

| Path | Content |
|---|---|
| `src/` | all code: `wlasl_extract.py`, `wlasl_preprocessing.py`, `wlasl_dataset.py`, `wlasl_models.py`, `wlasl_train.py`, `wlasl_train_final.py`, `wlasl_experiments.py`, `wlasl_evaluate.py`, `wlasl_metrics.py`, **`wlasl_inference.py`** (prediction API), `wlasl_predict.py` (command line) |
| `src/tools/` | data tools: `check_failures.py` (why downloads failed, per website), `make_alive_csv.py` (drops dead websites), `check_nohand.py`, `debug_youtube.py` |
| `artifacts/` | trained models, one folder per vocabulary size (`wlasl2000/final.pt` is included; copy `wlasl100/final.pt` from your own run) |
| `notebooks/` | `01_data_understanding.ipynb`, `02_experiments_results.ipynb` (tables and figures from the result files), `03_train_on_colab.ipynb` (the 2000-word training on a free Colab GPU) |
| `tests/` | automatic tests (run `python -m pytest -q tests`) |
| `reports/` | the report (PDF) and copies of the result tables |
| `data/` | metadata CSVs only (see `data/README.md`) |

Generated and ignored by git: `kp*/` (keypoints), `processed*/`, `runs/`, `final_model*/`.

## Setup

```
python -m venv .venv
.venv\Scripts\activate                       # Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt    # Python 3.9 - 3.12
python -m pytest -q tests                    # everything should pass (some tests skip without data/model)
```

All commands below run from this folder (`wlasl/ml/`).

## Using the model (Backend integration)

```python
import sys
sys.path.insert(0, "wlasl/ml/src")
from wlasl_inference import predict_video, predict_keypoints

result = predict_video("sign.mp4", top_k=5)                 # a video file
result = predict_keypoints(keypoints)                       # numpy array (frames, 258), see below
```

The first call loads the largest model found in `artifacts/` (or pass `model_path=`); later calls reuse it.
Command line: `python src/wlasl_predict.py sign.mp4 [--bbox x1,y1,x2,y2] [--json]`.

### Input

| Function | Argument | Meaning |
|---|---|---|
| `predict_video` | `video_path` | path of a video with **one signed word** |
| | `top_k` (default 5) | number of candidate words returned |
| | `bbox` (optional) | `(x1, y1, x2, y2)` in pixels around the signer. If omitted, the centre of the frame (width = 0.9 x height) is used |
| `predict_keypoints` | `keypoints` | float array `(frames, 258)` in the layout below |

Keypoint layout per frame (MediaPipe Holistic, coordinates relative to the cropped frame, 0 = not detected):
`pose 33 x (x, y, z, visibility) = 132`, then `left hand 21 x (x, y, z) = 63`, then `right hand 21 x (x, y, z) = 63`.
The CV team's 126-value hand-only keypoints are **not** enough: the model also needs the body (shoulders, elbows,
wrists, nose, mouth) for its normalisation.

### Output (always a JSON-serialisable dict)

```json
{
  "status": "ok",
  "language": "ASL",
  "dataset": "WLASL2000",
  "text": "drink",
  "confidence": 0.927,
  "top_k": [{"gloss": "drink", "label": 17, "confidence": 0.927},
            {"gloss": "how",   "label": 52, "confidence": 0.015}],
  "n_frames_used": 54,
  "hand_frac": 0.46,
  "bbox": [28, 0, 542, 480],
  "warnings": []
}
```

If the clip cannot be used, the function **returns** (does not raise) an error result:

```json
{"status": "error", "language": "ASL", "error_code": "no_hand",
 "message": "No hand was detected in the video (is the signer inside the crop?).",
 "text": null, "confidence": 0.0, "top_k": [], "warnings": []}
```

`error_code` is one of `no_hand`, `too_short`, `no_pose`, `unreadable_video`. A missing file raises
`FileNotFoundError`; a keypoint array of the wrong shape raises `ValueError`.
`confidence` is a softmax probability over all words; with many words it is low even for correct answers
(show the top-k to the user, not only the first word). `text` / `confidence` are named like the other tracks'
results; there is no Arabic translation field because the vocabulary is English glosses.

## Training and preprocessing are the same code

The most important rule: what the model sees at prediction time must be exactly what it saw in training.

- `preprocessing.clip_to_model_input()` (trim resting frames, keep 9 pose points + both hands, normalise by
  shoulder midpoint and shoulder width, fix the length) is the function `wlasl_inference.py` calls. The training arrays
  `processed*/` are built from the same steps.
- The model file stores the preprocessing definition (`preprocess`: version, `max_len`, `margin`, `min_len`,
  feature layout) and `WLASLPredictor` refuses a model that does not match the code.
- `tests/test_inference.py` checks that the serving function reproduces the training steps, and, when the real
  data is present, that rebuilding training rows from the raw keypoints gives **identical** arrays.
- One difference remains: training clips were cropped with the dataset's signer boxes. At prediction time the
  caller passes `bbox` or the centre of the frame is used. Give the signer's box when the signer is not centred.

## Reproduce an experiment (example: 2000 words)

```
# 1. keypoints (hours; resumable: run the same command again after an interruption)
python src/wlasl_extract.py --csv data/checked2000/wlasl2000_ok.csv --out_dir kp2000 --yt_workers 2

# 1b. two websites of the metadata are dead (aslpro.com: 404, aslsearch.com: a web page instead of a video).
#     Write a metadata file without them, then retry the temporary connection errors on the live sites only
python src/tools/check_failures.py                  # table: per website, how many worked and why the rest failed
python src/tools/make_alive_csv.py                  # -> data/checked2000/wlasl2000_alive.csv
python src/wlasl_extract.py --csv data/checked2000/wlasl2000_alive.csv --out_dir kp2000 --retry_failed --workers 2 --yt_workers 2

# 2. training arrays
python src/wlasl_preprocessing.py --meta data/checked2000/wlasl2000_alive.csv --out_dir processed2000 --stats
python src/wlasl_preprocessing.py --meta data/checked2000/wlasl2000_alive.csv --out_dir processed2000 --max_len 80

# 3. compare models with 3 seeds on the validation set, then the test set once
#    (hours on a laptop CPU; notebooks/03_train_on_colab.ipynb runs the same steps on a Colab GPU)
python src/wlasl_experiments.py --processed processed2000 --root runs/exp2000 --results results2000 --only transformer,cnn
python src/wlasl_experiments.py --test --final --processed processed2000 --root runs/exp2000 --results results2000 --only transformer,cnn

# 4. final model on train + val, evaluation, save for the backend
python src/wlasl_train_final.py --processed processed2000 --out final_model2000 --name WLASL2000
python src/wlasl_evaluate.py --run final_model2000 --ckpt final.pt --split test --final --processed processed2000 --meta data/checked2000/wlasl2000_alive.csv
copy final_model2000\final.pt artifacts\wlasl2000\final.pt
```

The validation set picks the model and the settings; the test set is evaluated once, after the choice
(`--final` is required for it). YouTube downloads need `yt-dlp` and the deno runtime (see `requirements.txt`).

## Results

### WLASL100 (first complete run)

Top-1 / top-5 accuracy in %, mean of 3 seeds (997 clips: train 667, val 170, test 160):

| Model | Parameters | Validation | Test |
|---|---|---|---|
| **Transformer** | 291,812 | **64.3 / 83.7** | **55.6 / 78.1** |
| 1D-CNN | 257,764 | 53.9 / 79.0 | 44.8 / 74.8 |
| BiGRU | 205,924 | 45.9 / 70.8 | 28.8 / 60.6 |

Final Transformer (train + val, one run): test **66.9 / 80.6**. Ablations (left-right flip, no augmentation,
dropout 0.5) are in the notebook and the report. One accuracy value is uncertain by about +/- 7 points
because the validation and test sets have only 170 and 160 clips.

### WLASL2000 (Colab T4 GPU, about 5 minutes per training run)

Data after the downloads: of the 13,785 metadata rows, 3,592 (26%) are on two websites that no longer serve
videos, and 10,161 of the remaining 10,193 rows were downloaded. After preprocessing 10,035 clips are used
(train 6,369, validation 2,016, test 1,650). One word has all its clips on the dead sites, so there are 1,999 words
with at least one clip, and about 3.3 training clips per word (half of WLASL100). Chance level is 0.05%.

Validation set, mean of 3 seeds (top-1 / top-5 in %):

| Setting | Parameters | Validation |
|---|---|---|
| **Transformer** (hidden 128, dropout 0.3) | 536,912 | **26.0 / 49.2** |
| Transformer, dropout 0.2 | 536,912 | 25.8 / 48.4 |
| Transformer, hidden 256 | 1,596,112 | 23.0 / 44.4 |
| 1D-CNN | 746,064 | 12.6 / 30.2 |

The plain Transformer and the dropout 0.2 variant are tied (the difference is smaller than the spread between
seeds), so the simpler default was kept. Only this chosen setting was evaluated on the test set:

| Model | Test top-1 / top-5 |
|---|---|
| Transformer, train only, mean of 3 seeds | 23.9 / 47.5 |
| **Final model** (train + val, one run, `artifacts/wlasl2000/final.pt`) | **29.0 / 54.6** (per-word average 27.3) |

How to read this:
- Every run reaches about 94 to 97% training accuracy (with augmentation) against about 26% on validation:
  the model memorises the few clips per word. More clips per word is what would help most.
- The drop from validation (26.0) to test (23.9) is only 2 points, much smaller than for 100 words, because the
  validation set is larger (2,016 clips; the uncertainty of one accuracy value is about +/- 2 points) and the choice
  between settings is less noisy.
- The final model is 5 points above the train-only models. Its test accuracy by video source is very uneven
  (`results2000/final_eval_test.json`): `asl5200` 15.2% (520 clips), all other sources together 35.4% (1,130 clips),
  for example `aslu` 47.7%, `signschool` 31.0%, `asldeafined` 30.9%, `spreadthesign` 27.9%. The source `asl5200` is
  9.7% of the training clips, 19.3% of the validation clips and 31.9% of the test clips, so the test set is dominated by a
  source the model hardly saw in training; adding the validation clips (many more `asl5200` clips) probably explains a
  large part of the improvement, but this was not checked for the train-only models.
- The result tables are in `results2000/` (`val_summary.csv`, `test_summary.csv`, per-run files, and the training
  histories in `results2000/histories/`); `notebooks/02_experiments_results.ipynb` shows them.

## Known limitations

- Few clips per word (about 6.7 training clips per word for 100 words, fewer for larger vocabularies): the
  main limit of accuracy. Larger vocabularies are expected to score clearly lower.
- 98% of the WLASL100 test rows belong to signers that are also in the training data; results are not for new signers.
- Accuracy differs strongly between video sources.
- Trained on dictionary-style videos (plain background, centred signer); webcam videos were not tested.
- Closed vocabulary: there is no "not one of these words" output.
