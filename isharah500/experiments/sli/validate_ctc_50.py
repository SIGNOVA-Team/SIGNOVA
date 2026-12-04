from pathlib import Path
import json
import numpy as np
from tqdm import tqdm

import feats as F

# Reuse the CTC scoring implementation without
# running the previous 21-sample experiment.
source = Path("optimize_ctc.py").read_text(
    encoding="utf-8-sig"
)

setup = source.split("data = json.loads(")[0]

exec(compile(setup, "optimize_ctc.py", "exec"))

DATA = ROOT / "finetuning_data"

index = json.loads(
    (DATA / "ish_index.json").read_text(
        encoding="utf-8-sig"
    )
)

samples = [
    r for r in index
    if r["splits"]["SI"] == "dev"
]

assert len(samples) == 50

features = np.load(DATA / "ish_feats.npz")

candidate_set = set(valid_candidates)

coverage = sum(
    tuple(r["gloss"].split()) in candidate_set
    for r in samples
)

print("===== VALIDATION =====")
print("Samples:", len(samples))
print("Candidate coverage:", coverage, "/", len(samples))


def infer_sf1(x, speed):

    timestamps = (
        np.arange(len(x)) * 1000.0 / (15 * speed)
    )

    if speed != 1.0:
        x = F.resample(x, timestamps)

    lp = session.run(
        None,
        {
            session.get_inputs()[0].name:
            x[None].astype(np.float32)
        }
    )[0][0].astype(np.float64)

    lp -= np.logaddexp.reduce(
        lp, axis=-1, keepdims=True
    )

    return lp


report = []

for row in tqdm(samples, desc="Validating CTC + TTA"):

    sid = row["id"]
    ref = row["gloss"].split()

    x = features[sid].astype(np.float32)

    assert x.ndim == 2
    assert x.shape[1] == 356
    assert np.isfinite(x).all()

    scores = []

    for speed in [0.8, 1.0, 1.2]:

        lp = infer_sf1(x, speed)

        if speed == 1.0:
            ids, _ = greedy(lp)
            raw = [glosses[i - 1] for i in ids]

        scores.append(ctc_scores(lp))

    fused = (
        np.logaddexp.reduce(
            np.stack(scores), axis=0
        ) - np.log(len(scores))
    )

    predictions = {
        "greedy": raw,
        "exact_ctc": best_sentence(scores[1]),
        "ctc_tta": best_sentence(fused)
    }

    record = {
        "sample_id": sid,
        "reference": ref,
        "candidate_covered": tuple(ref) in candidate_set
    }

    for name, pred in predictions.items():

        record[name] = {
            "prediction": pred,
            "errors": int(_edits(ref, pred)),
            "exact": int(ref == pred)
        }

    report.append(record)

features.close()

Path("ctc_validation_50_results.json").write_text(
    json.dumps(report, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

tokens = sum(len(r["reference"]) for r in report)

print("\n===== VALIDATION RESULTS =====")
print("Samples:", len(report))
print("Reference tokens:", tokens)
print("Candidate coverage:", coverage, "/", len(report))

for name in ["greedy", "exact_ctc", "ctc_tta"]:

    errors = sum(r[name]["errors"] for r in report)
    exact = sum(r[name]["exact"] for r in report)

    print(f"\n{name.upper()}")
    print("Errors:", errors)
    print("Correct sentences:", exact)
    print(f"GER: {100 * errors / tokens:.2f}%")
    print(f"Exact Match: {100 * exact / len(report):.2f}%")

print("\nVALIDATION COMPLETE")
