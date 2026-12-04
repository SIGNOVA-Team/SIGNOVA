import os
from pathlib import Path
from pathlib import Path
import csv
import json
import sys
import numpy as np
import onnxruntime as ort
from tqdm import tqdm

import feats as F

ROOT = Path(__file__).resolve().parent
REPO = ROOT / "sli-ai-main" / "sli-ai-main"

sys.path.insert(0, str(REPO))

from training.sentences.ctc import greedy, _edits

SOURCE = Path(
    str(Path(os.environ["SIGNOVA_POSE_ROOT"]))
)

TRAIN = Path(
    str(Path(os.environ["SIGNOVA_DATA_ROOT"]) / 'metadata/isharah500_si_train.csv')
)

vocab = json.loads(
    (ROOT / "vocab.json").read_text(encoding="utf-8-sig")
)

glosses = vocab["glosses"]

token_to_id = {
    word: i + 1 for i, word in enumerate(glosses)
}

with TRAIN.open(encoding="utf-8-sig") as f:
    candidates = sorted({
        tuple(row["gloss"].split())
        for row in csv.DictReader(f)
        if row["gloss"].strip()
    })

# Only score sentences supported by the model vocabulary.
valid_candidates = [
    c for c in candidates
    if all(word in token_to_id for word in c)
]

assert valid_candidates

sequences = [
    [token_to_id[w] for w in c]
    for c in valid_candidates
]

session = ort.InferenceSession(
    str(ROOT / "sli-sentences-phone-v1.onnx"),
    providers=["CPUExecutionProvider"]
)

# Build all CTC target sequences once.
expanded = []

for seq in sequences:
    states = [0]
    for token in seq:
        states.extend([token, 0])
    expanded.append(states)

lengths = np.array([len(s) for s in expanded])
width = int(lengths.max())
count = len(expanded)

states = np.zeros((count, width), dtype=np.int64)

for i, seq in enumerate(expanded):
    states[i, :len(seq)] = seq

valid = np.arange(width)[None, :] < lengths[:, None]

skip = np.zeros_like(valid)

skip[:, 2:] = (
    (states[:, 2:] != 0)
    & (states[:, 2:] != states[:, :-2])
)

skip &= valid


def ctc_scores(lp):

    alpha = np.full(
        (count, width), -np.inf
    )

    alpha[:, 0] = lp[0, 0]
    alpha[:, 1] = lp[0, states[:, 1]]

    for frame in lp[1:]:

        step = np.full_like(alpha, -np.inf)
        jump = np.full_like(alpha, -np.inf)

        step[:, 1:] = alpha[:, :-1]
        jump[:, 2:] = alpha[:, :-2]

        jump[~skip] = -np.inf

        alpha = np.logaddexp(
            np.logaddexp(alpha, step), jump
        )

        alpha += frame[states]
        alpha[~valid] = -np.inf

    idx = np.arange(count)

    return np.logaddexp(
        alpha[idx, lengths - 1],
        alpha[idx, lengths - 2]
    )


def convert_frame(frame):

    frame = frame / 1024.0

    parts = [
        frame[520:553],
        frame[42:510],
        frame[21:42],
        frame[:21]
    ]

    xyz = np.concatenate(parts)

    conf = np.concatenate([
        np.full(len(p), float(np.any(p != 0)))
        for p in parts
    ])

    return F.from_holistic(
        xyz, conf, 1.0, 1.0
    )


def infer(features, speed=1.0):

    timestamps = (
        np.arange(len(features))
        * 1000 / (30 * speed)
    )

    x = F.resample(features, timestamps)

    lp = session.run(
        None,
        {
            session.get_inputs()[0].name:
            x[None].astype(np.float32)
        }
    )[0][0].astype(np.float64)

    assert lp.shape[-1] == len(glosses) + 1

    # Ensure normalized log probabilities.
    lp -= np.logaddexp.reduce(
        lp, axis=-1, keepdims=True
    )

    return lp


def best_sentence(scores):

    if not np.isfinite(scores).any():
        raise ValueError("No valid CTC candidate")

    index = int(np.argmax(scores))

    return list(valid_candidates[index])


data = json.loads(
    (ROOT / "sli_decoding_results.json").read_text(
        encoding="utf-8-sig"
    )
)

CACHE = ROOT / "ctc_logprobs_cache"
CACHE.mkdir(exist_ok=True)

report = []

print("Training sentences:", len(candidates))
print("Scorable sentences:", len(valid_candidates))
print("Samples:", len(data))

coverage = sum(
    tuple(row["reference"]) in valid_candidates
    for row in data
)

print("Candidate coverage:", coverage, "/", len(data))

for row in tqdm(data, desc="CTC optimization"):

    sid = row["sample_id"]

    raw = np.load(SOURCE / f"{sid}_v2.npy")

    features = np.stack([
        convert_frame(frame) for frame in raw
    ])

    scores = []
    base_lp = None

    for speed in [0.8, 1.0, 1.2]:

        path = CACHE / f"{sid}_{speed}.npy"

        if path.exists():
            lp = np.load(path)
        else:
            lp = infer(features, speed)
            np.save(path, lp)

        if speed == 1.0:
            base_lp = lp

        scores.append(ctc_scores(lp))

    ids, _ = greedy(base_lp)

    raw_prediction = [
        glosses[i - 1] for i in ids
    ]

    # Average sentence probabilities across speeds.
    tta_scores = (
        np.logaddexp.reduce(
            np.stack(scores), axis=0
        ) - np.log(len(scores))
    )

    predictions = {
        "greedy": raw_prediction,
        "correction": row["after"],
        "exact_ctc": best_sentence(scores[1]),
        "ctc_tta": best_sentence(tta_scores)
    }

    ref = row["reference"]

    record = {
        "sample_id": sid,
        "reference": ref
    }

    for name, hyp in predictions.items():

        record[name] = {
            "prediction": hyp,
            "errors": int(_edits(ref, hyp)),
            "exact": int(ref == hyp)
        }

    report.append(record)

    (ROOT / "ctc_optimization_results.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )


tokens = sum(len(r["reference"]) for r in report)

print("\n===== OPTIMIZATION RESULTS =====")
print("Samples:", len(report))
print("Reference tokens:", tokens)

for name in [
    "greedy",
    "correction",
    "exact_ctc",
    "ctc_tta"
]:

    errors = sum(r[name]["errors"] for r in report)
    exact = sum(r[name]["exact"] for r in report)

    print(f"\n{name.upper()}")
    print("Errors:", errors)
    print(f"GER: {100 * errors / tokens:.2f}%")
    print(f"Exact Match: {100 * exact / len(report):.2f}%")

print("\nOPTIMIZATION COMPLETE")
