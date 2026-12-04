import os
from pathlib import Path
from pathlib import Path
import json
import numpy as np
import cv2
from tqdm import tqdm

import feats as F
from holistic_extractor import HolisticExtractor

ROOT = Path(__file__).resolve().parent
RAW = Path(str(Path(os.environ["SIGNOVA_DATA_ROOT"]) / 'data/raw/isharah500'))

OUT = ROOT / "finetuning_data"
CACHE = OUT / "features"
CACHE.mkdir(exist_ok=True)

FPS = 30

samples = json.loads(
    (OUT / "selected_samples.json").read_text(
        encoding="utf-8-sig"
    )
)

ids = {r["id"] for r in samples}

print("Locating sample folders...", flush=True)

folders = {
    p.name: p
    for p in RAW.rglob("*")
    if p.is_dir() and p.name in ids
}

assert set(folders) == ids, "Missing sample folders"

print("Sample folders:", len(folders))

for row in tqdm(samples, desc="Extracting SF1"):

    sid = row["id"]
    destination = CACHE / f"{sid}.npy"

    if destination.exists():
        x = np.load(destination)
        if (
            x.ndim == 2
            and x.shape[1] == 356
            and len(x) > 0
            and np.isfinite(x).all()
        ):
            continue

    frames = sorted(folders[sid].glob("*.jpg"))

    assert frames, f"No frames: {sid}"

    extractor = HolisticExtractor()
    features = []

    try:
        for path in tqdm(frames, desc=sid, leave=False):

            image = cv2.imread(str(path))

            if image is None:
                raise ValueError(f"Unreadable frame: {path}")

            features.append(extractor.extract(image))

    finally:
        extractor.close()

    features = np.asarray(features, dtype=np.float32)

    assert features.ndim == 2
    assert features.shape[1] == 356
    assert np.isfinite(features).all()

    timestamps = np.arange(len(features)) * 1000.0 / FPS

    features = F.resample(
        features, timestamps
    ).astype(np.float16)

    assert len(features) > 0
    assert np.isfinite(features).all()

    temp = CACHE / f"{sid}.tmp.npy"
    np.save(temp, features)
    temp.replace(destination)

    tqdm.write(f"Saved {sid}: {features.shape}")

arrays = {}
index = []

for row in samples:

    x = np.load(CACHE / f"{row['id']}.npy")

    arrays[row["id"]] = x

    index.append({
        **row,
        "frames": len(x)
    })

np.savez(OUT / "ish_feats.npz", **arrays)

(OUT / "ish_index.json").write_text(
    json.dumps(index, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

print("\n===== EXTRACTION COMPLETE =====")
print("Train:", sum(r["splits"]["SI"] == "train" for r in index))
print("Dev:", sum(r["splits"]["SI"] == "dev" for r in index))
print("Total samples:", len(arrays))
print("Feature dimension: 356")
print("Feature FPS: 15")
print("STATUS: SUCCESS")