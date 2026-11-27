"""
Step 3: turn the raw keypoint files (T, 258) into clean, fixed-size model input.

What it does to every clip (the decisions come from 01_data_understanding.ipynb):
  1. TRIM     cut leading/trailing frames where no hand is detected (the signer is resting),
              keeping a small margin. Clips with no hand at all are dropped.
  2. SELECT   keep only 9 upper-body pose points (nose, mouth x2, shoulders, elbows, wrists).
              Hips/knees/ankles are dropped: they are outside the frame and have visibility ~0.
              Keep x, y only (z from a single camera is noisy).
  3. NORMALISE per frame: subtract the shoulder midpoint; per clip: divide by the median
              shoulder width. So the result does not depend on where the person stands or zoom.
              Missing hands stay exactly 0 and get a "hand present" flag.
  4. FIX LENGTH  longer clips are uniformly resampled down to max_len, shorter ones are
              zero-padded at the end. The real length is saved so the model can ignore padding.

Feature layout of one frame (N_FEATURES = 104):
  [  0: 18]  pose  9 points x (x, y):  nose, mouth_l, mouth_r, l_shoulder, r_shoulder,
                                       l_elbow, r_elbow, l_wrist, r_wrist
  [ 18: 60]  left hand  21 points x (x, y)
  [ 60:102]  right hand 21 points x (x, y)
  [102]      left hand present flag (1/0)
  [103]      right hand present flag (1/0)

Usage (inside the .venv):
  python wlasl_preprocessing.py --stats                 # only print statistics, saves nothing
  python wlasl_preprocessing.py --max_len 96            # build processed/{train,val,test}.npz
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

POSE = slice(0, 132)
LH = slice(132, 195)
RH = slice(195, 258)

POSE_KEEP = [0, 9, 10, 11, 12, 13, 14, 15, 16]
L_SH, R_SH = 11, 12  # shoulder indices in the full 33-point pose
N_FEATURES = len(POSE_KEEP) * 2 + 21 * 2 * 2 + 2  # 104

PREPROCESS_VERSION = 1  # bump it whenever trimming/normalisation changes the features
DEFAULT_MARGIN = 3
DEFAULT_MIN_LEN = 8


def split_parts(x):
    pose = x[:, POSE].reshape(-1, 33, 4)[:, :, :2]
    lh = x[:, LH].reshape(-1, 21, 3)[:, :, :2]
    rh = x[:, RH].reshape(-1, 21, 3)[:, :, :2]
    lh_on = np.abs(x[:, LH]).sum(1) > 0
    rh_on = np.abs(x[:, RH]).sum(1) > 0
    return pose, lh, rh, lh_on, rh_on


def trim(x, margin=DEFAULT_MARGIN):
    """Cut resting frames at both ends. Returns None if no hand is ever detected."""
    on = (np.abs(x[:, LH]).sum(1) > 0) | (np.abs(x[:, RH]).sum(1) > 0)
    idx = np.flatnonzero(on)
    if len(idx) == 0:
        return None
    return x[max(0, idx[0] - margin) : idx[-1] + margin + 1]


def normalize(x):
    """(T, 258) raw -> (T, 104) features. Returns None if the shoulders are never found."""
    pose, lh, rh, lh_on, rh_on = split_parts(x)
    width = np.linalg.norm(pose[:, L_SH] - pose[:, R_SH], axis=1)
    valid = width > 1e-3
    if not valid.any():
        return None
    # frames where the pose was lost borrow the nearest frame that has one
    vidx = np.flatnonzero(valid)
    nearest = vidx[np.abs(vidx[None, :] - np.arange(len(x))[:, None]).argmin(1)]
    pose = pose[nearest]
    center = (pose[:, L_SH] + pose[:, R_SH]) / 2  # (T, 2)
    scale = max(float(np.median(width[valid])), 1e-3)

    pose_n = (pose[:, POSE_KEEP] - center[:, None]) / scale
    lh_n = (lh - center[:, None]) / scale * lh_on[:, None, None]  # missing hand stays 0
    rh_n = (rh - center[:, None]) / scale * rh_on[:, None, None]

    T = len(x)
    feats = np.concatenate(
        [
            pose_n.reshape(T, -1),
            lh_n.reshape(T, -1),
            rh_n.reshape(T, -1),
            lh_on[:, None],
            rh_on[:, None],
        ],
        axis=1,
    )
    return feats.astype(np.float32)


def fix_length(f, max_len):
    """Resample down to max_len, or zero-pad up to it. Returns (array, real_length)."""
    T = len(f)
    if T > max_len:
        idx = np.linspace(0, T - 1, max_len).round().astype(int)
        return f[idx], max_len
    out = np.zeros((max_len, f.shape[1]), np.float32)
    out[:T] = f
    return out, T


def prepare_clip(x, margin=DEFAULT_MARGIN, min_len=DEFAULT_MIN_LEN):
    """raw (T,258) -> (features (T',104), reason). features is None if the clip is dropped."""
    t = trim(x, margin)
    if t is None:
        return None, "no_hand"
    if len(t) < min_len:
        return None, "too_short"
    f = normalize(t)
    if f is None:
        return None, "no_pose"
    return f, None


def clip_to_model_input(raw, max_len, margin=DEFAULT_MARGIN, min_len=DEFAULT_MIN_LEN):
    """Raw keypoints (T, 258) -> what the model receives: (x (max_len, 104), real length, reason).

    This is the function inference uses. The training arrays (processed/*.npz) are built from the
    same two steps (prepare_clip, then fix_length), and tests check that both give identical numbers.
    x is None when the clip is dropped; reason is then no_hand / too_short / no_pose.
    """
    feats, why = prepare_clip(raw, margin, min_len)
    if feats is None:
        return None, 0, why
    x, length = fix_length(feats, max_len)
    return x, length, None


def preprocess_config(max_len, margin=DEFAULT_MARGIN, min_len=DEFAULT_MIN_LEN):
    """Everything that defines the preprocessing; saved next to the data and inside the model file."""
    return {
        "version": PREPROCESS_VERSION,
        "max_len": int(max_len),
        "margin": int(margin),
        "min_len": int(min_len),
        "n_features": N_FEATURES,
        "pose_keep": list(POSE_KEEP),
    }


def load_table(meta_csv, kp_dir):
    """Rows of the metadata csv that have a finished keypoint file (reads keypoints_log.csv)."""
    kp_dir = Path(kp_dir)
    meta = pd.read_csv(meta_csv, dtype={"video_id": str})
    log = pd.read_csv(kp_dir / "keypoints_log.csv", dtype={"video_id": str})
    log = log.rename(columns={"status": "kp_status"})[["video_id", "kp_status"]]
    m = meta.merge(log, on="video_id", how="inner")
    m = m[m.kp_status == "ok"].copy()
    m["kp_path"] = m.video_id.map(lambda v: kp_dir / "keypoints" / f"{v}.npy")
    return m[m.kp_path.map(lambda p: p.exists())].reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", default="checked100/wlasl100_ok.csv")
    ap.add_argument("--kp_dir", default="kp2000")
    ap.add_argument("--out_dir", default="processed")
    ap.add_argument("--max_len", type=int, default=96)
    ap.add_argument(
        "--margin", type=int, default=DEFAULT_MARGIN, help="frames kept around the signing part"
    )
    ap.add_argument("--min_len", type=int, default=DEFAULT_MIN_LEN)
    ap.add_argument("--stats", action="store_true", help="print statistics only, save nothing")
    args = ap.parse_args()

    df = load_table(args.meta, args.kp_dir)
    print(f"clips with keypoints: {len(df)}")

    feats, keep, dropped = [], [], {}
    for i, r in enumerate(df.itertuples()):
        f, why = prepare_clip(np.load(r.kp_path), args.margin, args.min_len)
        if f is None:
            dropped[why] = dropped.get(why, 0) + 1
        else:
            feats.append(f)
            keep.append(i)
    df = df.iloc[keep].reset_index(drop=True)
    lens = np.array([len(f) for f in feats])

    print(f"kept: {len(df)}   dropped: {dropped if dropped else 0}")
    print(f"trimmed length  mean {lens.mean():.1f}   min {lens.min()}   max {lens.max()}")
    print("percentiles:", {q: int(np.percentile(lens, q)) for q in (50, 90, 95, 99)})
    over = int((lens > args.max_len).sum())
    print(
        f"clips longer than max_len={args.max_len}: {over} ({100 * over / len(lens):.1f}%)  -> resampled"
    )
    allf = np.concatenate(feats)
    print(
        f"features: {N_FEATURES}   NaN: {int(np.isnan(allf).any())}   "
        f"value range (hands/pose, flags excluded): {allf[:, :102].min():.2f} .. {allf[:, :102].max():.2f}"
    )
    print("per split:", df.split.value_counts().to_dict())

    if args.stats:
        return

    out = Path(args.out_dir)
    out.mkdir(exist_ok=True)
    for s in ("train", "val", "test"):
        idx = np.flatnonzero(df.split.values == s)
        if len(idx) == 0:
            print(f"{s}: no clips, skipped")
            continue
        X = np.zeros((len(idx), args.max_len, N_FEATURES), np.float32)
        L = np.zeros(len(idx), np.int64)
        for k, i in enumerate(idx):
            X[k], L[k] = fix_length(feats[i], args.max_len)
        np.savez_compressed(
            out / f"{s}.npz",
            X=X,
            lengths=L,
            labels=df.label.values[idx].astype(np.int64),
            video_ids=df.video_id.values[idx],
            glosses=df.gloss.values[idx],
        )
        print(f"{s}: saved {X.shape} -> {out / (s + '.npz')}")
    (out / "config.json").write_text(
        json.dumps(preprocess_config(args.max_len, args.margin, args.min_len), indent=2)
    )


if __name__ == "__main__":
    main()
