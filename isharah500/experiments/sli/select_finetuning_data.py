import os
from pathlib import Path
from pathlib import Path
import csv
import json
import random

ROOT = Path(str(Path(os.environ["SIGNOVA_DATA_ROOT"])))
OUT = Path("finetuning_data")
OUT.mkdir(exist_ok=True)

vocab = json.loads(
    Path("vocab.json").read_text(
        encoding="utf-8-sig"
    )
)

known = set(vocab["glosses"])

rng = random.Random(42)

used_dev = {
    r["sample_id"]
    for r in json.loads(
        Path("sli_decoding_results.json").read_text(
            encoding="utf-8-sig"
        )
    )
}

selected = []

for split, limit in [("train", 100), ("dev", 50)]:

    path = ROOT / "metadata" / f"isharah500_si_{split}.csv"

    with path.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    eligible = [
        r for r in rows
        if r["gloss"].strip()
        and all(w in known for w in r["gloss"].split())
        and r["sample_id"] not in used_dev
    ]

    groups = {}

    for row in eligible:
        signer = row["sample_id"].split("_")[0]
        groups.setdefault(signer, []).append(row)

    print(f"\n===== {split.upper()} =====")
    print("Available:", len(rows))
    print("Eligible:", len(eligible))

    assert groups
    assert limit % len(groups) == 0

    per_signer = limit // len(groups)

    for signer, group in sorted(groups.items()):

        group.sort(key=lambda r: r["sample_id"])

        for row in rng.sample(group, per_signer):

            selected.append({
                "id": row["sample_id"],
                "signer": signer,
                "gloss": row["gloss"],
                "text": row["text"],
                "splits": {"SI": split}
            })

        print("Signer", signer, ":", per_signer)

train_ids = {
    r["id"] for r in selected
    if r["splits"]["SI"] == "train"
}

dev_ids = {
    r["id"] for r in selected
    if r["splits"]["SI"] == "dev"
}

assert len(train_ids) == 100
assert len(dev_ids) == 50
assert not train_ids & dev_ids
assert not dev_ids & used_dev

(OUT / "selected_samples.json").write_text(
    json.dumps(
        selected,
        ensure_ascii=False,
        indent=2
    ),
    encoding="utf-8"
)

(OUT / "vocab.json").write_text(
    json.dumps(
        vocab,
        ensure_ascii=False
    ),
    encoding="utf-8"
)

print("\n===== DATA SELECTION COMPLETE =====")
print("Train:", len(train_ids))
print("Dev:", len(dev_ids))
print("Test: 0")
print("Total:", len(selected))
