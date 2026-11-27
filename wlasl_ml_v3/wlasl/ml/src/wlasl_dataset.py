"""
Step 4: PyTorch Dataset + DataLoaders for the processed keypoints.

Reads processed/{train,val,test}.npz (made by wlasl_preprocessing.py) and returns, per clip:
    x       float32 (max_len, 104)   features (see wlasl_preprocessing.py for the layout)
    length  int                      real number of frames (the rest is zero padding)
    label   int                      class id 0..99

Augmentation is applied to the TRAIN split only, on the real frames, before padding.
Every augmentation keeps the rule "a missing hand is exactly 0 and its flag is 0".

Usage:
    from wlasl_dataset import make_loaders, AugConfig
    loaders, n_classes = make_loaders("processed", batch_size=32, aug=AugConfig())

Self-test (inside the .venv):
    python wlasl_dataset.py
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from wlasl_preprocessing import N_FEATURES, fix_length

N_POINTS = 51                      # 9 pose + 21 left hand + 21 right hand
POSE_SWAP = [0, 2, 1, 4, 3, 6, 5, 8, 7]   # left <-> right pose points


@dataclass
class AugConfig:
    p_time: float = 0.5            # speed change
    speed_range: tuple = (0.8, 1.2)
    p_affine: float = 0.8          # small rotation + scale + shift
    rot_deg: float = 10.0
    scale_range: tuple = (0.9, 1.1)
    shift: float = 0.1             # in shoulder-widths
    noise: float = 0.01
    p_hand_drop: float = 0.05      # per frame, per hand: pretend the hand was not detected
    mirror_p: float = 0.0          # horizontal flip with hands swapped. OFF by default:
                                   # most signers are right-handed, we test it in step 6.


# ------------------------------------------------------------ augmentations
def mirror(f):
    """Flip left <-> right: negate x, swap left/right pose points, swap the two hands and flags."""
    T = len(f)
    pose = f[:, :18].reshape(T, 9, 2)[:, POSE_SWAP]
    lh = f[:, 18:60].reshape(T, 21, 2)
    rh = f[:, 60:102].reshape(T, 21, 2)
    sign = np.array([-1.0, 1.0], np.float32)
    out = np.empty_like(f)
    out[:, :18] = (pose * sign).reshape(T, -1)
    out[:, 18:60] = (rh * sign).reshape(T, -1)
    out[:, 60:102] = (lh * sign).reshape(T, -1)
    out[:, 102], out[:, 103] = f[:, 103], f[:, 102]
    return out


def time_warp(f, speed):
    """speed > 1 = faster = fewer frames. Nearest-frame resampling (never blends a hand with a gap)."""
    T = len(f)
    new_T = max(2, round(T / speed))
    idx = np.linspace(0, T - 1, new_T).round().astype(int)
    return f[idx]


def _point_mask(f):
    """(T, 51) 1 where the point really exists (pose always, hands only if flagged)."""
    T = len(f)
    m = np.ones((T, N_POINTS), np.float32)
    m[:, 9:30] = f[:, 102:103]
    m[:, 30:51] = f[:, 103:104]
    return m


def affine(f, rng, cfg):
    T = len(f)
    pts = f[:, :102].reshape(T, N_POINTS, 2)
    mask = _point_mask(f)[:, :, None]
    a = np.deg2rad(rng.uniform(-cfg.rot_deg, cfg.rot_deg))
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]], np.float32)
    s = rng.uniform(*cfg.scale_range)
    t = rng.uniform(-cfg.shift, cfg.shift, size=2).astype(np.float32)
    pts = (pts @ R.T) * s + t * mask            # zeros (missing) stay zeros
    out = f.copy()
    out[:, :102] = (pts * mask).reshape(T, -1)
    return out


def add_noise(f, rng, sigma):
    T = len(f)
    mask = _point_mask(f)[:, :, None]
    pts = f[:, :102].reshape(T, N_POINTS, 2)
    pts = pts + rng.normal(0, sigma, pts.shape).astype(np.float32) * mask
    out = f.copy()
    out[:, :102] = pts.reshape(T, -1)
    return out


def hand_dropout(f, rng, p):
    out = f.copy()
    for lo, hi, flag in ((18, 60, 102), (60, 102, 103)):
        drop = rng.random(len(f)) < p
        out[drop, lo:hi] = 0.0
        out[drop, flag] = 0.0
    return out


def augment(f, rng, cfg):
    if rng.random() < cfg.p_time:
        f = time_warp(f, rng.uniform(*cfg.speed_range))
    if rng.random() < cfg.mirror_p:
        f = mirror(f)
    if rng.random() < cfg.p_affine:
        f = affine(f, rng, cfg)
    if cfg.noise > 0:
        f = add_noise(f, rng, cfg.noise)
    if cfg.p_hand_drop > 0:
        f = hand_dropout(f, rng, cfg.p_hand_drop)
    return f.astype(np.float32)


# ------------------------------------------------------------------ dataset
class SignDataset(Dataset):
    def __init__(self, split, processed_dir="processed", augment_data=False, cfg=None, seed=0):
        d = np.load(Path(processed_dir) / f"{split}.npz", allow_pickle=True)
        self.X, self.lengths, self.labels = d["X"], d["lengths"], d["labels"]
        self.video_ids, self.glosses = d["video_ids"], d["glosses"]
        self.max_len = self.X.shape[1]
        self.augment = augment_data
        self.cfg = cfg or AugConfig()
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        L = int(self.lengths[i])
        if self.augment:
            f = augment(self.X[i, :L], self.rng, self.cfg)
            x, L = fix_length(f, self.max_len)
        else:
            x = self.X[i]
        return torch.from_numpy(np.ascontiguousarray(x)), torch.tensor(L), torch.tensor(int(self.labels[i]))


def make_loaders(processed_dir="processed", batch_size=32, aug=None, seed=0, num_workers=0):
    """Returns ({'train','val','test': DataLoader}, n_classes). Missing splits are skipped."""
    loaders, n_classes = {}, 0
    for s in ("train", "val", "test"):
        if not (Path(processed_dir) / f"{s}.npz").exists():
            continue
        ds = SignDataset(s, processed_dir, augment_data=(s == "train"), cfg=aug, seed=seed)
        n_classes = max(n_classes, int(ds.labels.max()) + 1)
        loaders[s] = DataLoader(ds, batch_size=batch_size, shuffle=(s == "train"),
                                num_workers=num_workers, drop_last=False)
    return loaders, n_classes


def make_final_loader(processed_dir="processed", batch_size=32, aug=None, seed=0):
    """Train + val together, for the final model. Returns (loader, n_classes).
    (The test labels are only read to count the classes; the test clips are never used.)"""
    tr = SignDataset("train", processed_dir, augment_data=True, cfg=aug, seed=seed)
    va = SignDataset("val", processed_dir)
    for name in ("X", "lengths", "labels", "video_ids", "glosses"):
        setattr(tr, name, np.concatenate([getattr(tr, name), getattr(va, name)]))
    n_classes = 0
    for s in ("train", "val", "test"):
        p = Path(processed_dir) / f"{s}.npz"
        if p.exists():
            n_classes = max(n_classes, int(np.load(p, allow_pickle=True)["labels"].max()) + 1)
    return DataLoader(tr, batch_size=batch_size, shuffle=True), n_classes


# ---------------------------------------------------------------- self-test
def _check_invariant(f):
    """Missing hand => coordinates exactly 0."""
    for lo, hi, flag in ((18, 60, 102), (60, 102, 103)):
        missing = f[:, flag] == 0
        if not np.all(f[missing, lo:hi] == 0):
            raise AssertionError("a missing hand has non-zero coordinates")


if __name__ == "__main__":
    loaders, n_classes = make_loaders("processed", batch_size=16)
    print("classes:", n_classes, "| splits:", {k: len(v.dataset) for k, v in loaders.items()})

    x, L, y = next(iter(loaders["train"]))
    print("batch x:", tuple(x.shape), "| lengths:", tuple(L.shape), "| labels:", tuple(y.shape))
    if x.shape[2] != N_FEATURES or torch.isnan(x).any():
        raise AssertionError("bad batch: wrong feature count or NaN")

    ds = loaders["train"].dataset
    rng = np.random.default_rng(0)
    for i in range(min(50, len(ds))):
        f = ds.X[i, :ds.lengths[i]]
        if not np.array_equal(mirror(mirror(f)), f):
            raise AssertionError("mirror twice must give the original")
        _check_invariant(f)
        cfg = AugConfig(mirror_p=0.5)
        for _ in range(5):
            g = augment(f, rng, cfg)
            if g.shape[1] != N_FEATURES or np.isnan(g).any():
                raise AssertionError("augmentation produced a bad clip")
            _check_invariant(g)
    print("self-test passed: mirror is reversible, missing hands stay zero, no NaN")
