import os
from pathlib import Path
from pathlib import Path
import csv
import json

ROOT = Path(__file__).resolve().parent

TRAIN = Path(
    str(Path(os.environ["SIGNOVA_DATA_ROOT"]) / 'metadata/isharah500_si_train.csv')
)

with TRAIN.open(encoding="utf-8-sig") as f:
    candidates = sorted({
        tuple(row["gloss"].split())
        for row in csv.DictReader(f)
        if row["gloss"].strip()
    })


def distance(ref, hyp):

    dp = list(range(len(hyp) + 1))

    for i, a in enumerate(ref, 1):

        current = [i]

        for j, b in enumerate(hyp, 1):

            current.append(min(
                dp[j] + 1,
                current[j - 1] + 1,
                dp[j - 1] + int(a != b)
            ))

        dp = current

    return dp[-1]


def correct(tokens):

    tokens = tuple(tokens)

    if not tokens or tokens in candidates:
        return list(tokens)

    ranked = sorted(
        (distance(tokens, c), c)
        for c in candidates
    )

    best_dist, best = ranked[0]

    # Conservative correction:
    # Only one edit and a unique nearest sentence.

    if (
        best_dist == 1
        and ranked[1][0] > best_dist
    ):
        return list(best)

    return list(tokens)


data = json.loads(
    (ROOT / "sli_benchmark.json").read_text(
        encoding="utf-8-sig"
    )
)

report = []

for row in data:

    ref = row["reference"]
    before = row["30"]["prediction"]
    after = correct(before)

    report.append({
        "sample_id": row["sample_id"],
        "reference": ref,
        "before": before,
        "after": after,
        "errors_before": distance(ref, before),
        "errors_after": distance(ref, after),
        "exact_before": int(ref == before),
        "exact_after": int(ref == after)
    })


tokens = sum(len(r["reference"]) for r in report)

print("\n===== DECODING RESULTS =====")
print("Training sentences:", len(candidates))
print("Samples:", len(report))
print("Reference tokens:", tokens)

for version in ["before", "after"]:

    errors = sum(
        r[f"errors_{version}"] for r in report
    )

    exact = sum(
        r[f"exact_{version}"] for r in report
    )

    print(f"\n{version.upper()}")
    print("Errors:", errors)
    print(f"GER: {100 * errors / tokens:.2f}%")
    print(f"Exact Match: {100 * exact / len(report):.2f}%")

changed = [
    r for r in report
    if r["before"] != r["after"]
]

print("\nCorrected predictions:", len(changed))

for r in changed:

    print("\nSample:", r["sample_id"])
    print("Reference:", " ".join(r["reference"]))
    print("Before:", " ".join(r["before"]))
    print("After:", " ".join(r["after"]))

(ROOT / "sli_decoding_results.json").write_text(
    json.dumps(report, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

print("\nDECODING CHECK COMPLETE")
