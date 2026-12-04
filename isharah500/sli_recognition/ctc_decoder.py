from pathlib import Path
import csv
import json
import numpy as np
import onnxruntime as ort
from tqdm import tqdm

from . import feats as F

ROOT = Path(__file__).resolve().parent

from .ctc import greedy, _edits



TRAIN = ROOT.parent / "metadata" / "isharah500_si_train.csv"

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





with TRAIN.open(encoding="utf-8-sig") as f:
    train_lookup = {
        " ".join(row["gloss"].split()): row["text"]
        for row in csv.DictReader(f)
    }
