import os
from pathlib import Path
from pathlib import Path
import csv
import json
import random
import time

from signova_recognizer import SignovaRecognizer
from ctc_decoder import _edits, valid_candidates

ROOT = Path(__file__).resolve().parent

DATA = Path(str(Path(os.environ["SIGNOVA_DATA_ROOT"])))
RAW = DATA / "data/raw/isharah500"

OUTPUT = ROOT / "signova_final_test.json"

previous = json.loads(
    (ROOT / "final_evaluation_results.json").read_text(
        encoding="utf-8-sig"
    )
)

excluded = {r["sample_id"] for r in previous}

with (DATA / "metadata/isharah500_si_test.csv").open(
    encoding="utf-8-sig"
) as f:
    rows = list(csv.DictReader(f))

rng = random.Random(2027)
samples = []

for signer in ["08", "10", "11", "12"]:

    group = sorted(
        [
            r for r in rows
            if r["sample_id"].startswith(signer + "_")
            and r["sample_id"] not in excluded
        ],
        key=lambda r: r["sample_id"]
    )

    samples.extend(rng.sample(group, 10))

ids = {r["sample_id"] for r in samples}

assert len(ids) == 40
assert not ids & excluded

folders = {
    p.name: p
    for p in RAW.rglob("*")
    if p.is_dir() and p.name in ids
}

assert set(folders) == ids

report = []

if OUTPUT.exists():
    report = json.loads(
        OUTPUT.read_text(encoding="utf-8-sig")
    )

completed = {r["sample_id"] for r in report}

assert completed.issubset(ids)
assert len(completed) == len(report)

model = SignovaRecognizer(mode="tta")
candidates = set(valid_candidates)

print("===== SIGNOVA FINAL TEST =====")
print("Selected:", len(samples))
print("Completed:", len(completed))
print("Previous test samples excluded:", len(excluded))

for row in samples:

    sid = row["sample_id"]

    if sid in completed:
        continue

    print(f"\n[{len(report)+1}/40] {sid}")

    start = time.perf_counter()

    result = model.predict_folder(
        folders[sid], fps=30
    )

    ref = row["gloss"].split()
    raw = result["raw_gloss"].split()
    pred = result["gloss"].split()

    record = {
        "sample_id": sid,
        "signer": sid.split("_")[0],
        "reference": ref,
        "greedy": raw,
        "tta": pred,
        "candidate_covered": tuple(ref) in candidates,
        "tokens": len(ref),
        "greedy_errors": int(_edits(ref, raw)),
        "tta_errors": int(_edits(ref, pred)),
        "greedy_exact": int(ref == raw),
        "tta_exact": int(ref == pred),
        "seconds": time.perf_counter() - start
    }

    report.append(record)

    temp = OUTPUT.with_suffix(".tmp")

    temp.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    temp.replace(OUTPUT)

    print("Reference:", " ".join(ref))
    print("Greedy:", " ".join(raw))
    print("CTC + TTA:", " ".join(pred))
    print("Saved:", len(report), "/ 40")


def summarize(rows):

    tokens = sum(r["tokens"] for r in rows)

    print("Samples:", len(rows))

    print("Candidate coverage:", sum(
        r["candidate_covered"] for r in rows
    ), "/", len(rows))

    for mode in ["greedy", "tta"]:

        errors = sum(
            r[f"{mode}_errors"] for r in rows
        )

        exact = sum(
            r[f"{mode}_exact"] for r in rows
        )

        print("\n", mode.upper())
        print("Correct sentences:", exact)
        print("Errors:", errors)
        print(f"GER: {100*errors/tokens:.2f}%")
        print(f"Accuracy: {100*exact/len(rows):.2f}%")


print("\n===== FINAL OVERALL RESULTS =====")

summarize(report)

print("\n===== PER-SIGNER RESULTS =====")

for signer in ["08", "10", "11", "12"]:

    print("\nSigner:", signer)

    summarize([
        r for r in report
        if r["signer"] == signer
    ])

print("\nMean seconds per sample:", round(
    sum(r["seconds"] for r in report) / len(report), 2
))

print("\nSIGNOVA FINAL TEST COMPLETE")
