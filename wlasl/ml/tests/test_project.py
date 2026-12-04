"""
Step 9: automatic tests.   Run from the project folder:

    python -m pip install pytest
    python -m pytest -q test_project.py

They use small made-up data (no videos, no keypoint files needed), so they run in seconds.
Tests that need PyTorch / OpenCV / matplotlib are skipped automatically if it is missing.
"""

import csv

import numpy as np
import pytest
import wlasl_metrics as metrics
import wlasl_preprocessing as pp

LH, RH = slice(132, 195), slice(195, 258)


# ------------------------------------------------------------------ helpers
def make_raw(T=50, right=(10, 30), left=None, seed=0):
    """Fake raw keypoints (T, 258): body always present, hands only in the given frame ranges."""
    rng = np.random.default_rng(seed)
    x = np.zeros((T, 258), np.float32)
    pose = np.zeros((T, 33, 4), np.float32)
    pose[:, :, 3] = 1
    base = rng.uniform(0.2, 0.8, (33, 2)).astype(np.float32)
    base[11], base[12] = [0.65, 0.5], [0.35, 0.5]  # shoulders, 0.3 apart
    pose[:, :, :2] = base
    x[:, :132] = pose.reshape(T, -1)
    for rng_frames, sl in ((right, RH), (left, LH)):
        if rng_frames:
            a, b = rng_frames
            x[a:b, sl] = rng.uniform(0.2, 0.8, (b - a, 21, 3)).astype(np.float32).reshape(b - a, -1)
    return x


def move_and_zoom(x, s, t):
    """Scale by s and shift by t every point that exists (zeros = missing stay zeros)."""
    y = x.copy()
    pose = y[:, :132].reshape(-1, 33, 4)
    pose[:, :, :2] = pose[:, :, :2] * s + t
    y[:, :132] = pose.reshape(len(y), -1)
    for sl in (LH, RH):
        on = np.abs(y[:, sl]).sum(1) > 0
        h = y[:, sl].reshape(-1, 21, 3)
        h[on, :, :2] = h[on, :, :2] * s + t
        y[:, sl] = h.reshape(len(y), -1)
    return y


def write_split(folder, split, n, n_classes=4, T=30, seed=0):
    """A tiny processed/<split>.npz like wlasl_preprocessing.py makes."""
    rng = np.random.default_rng(seed)
    X = np.zeros((n, T, pp.N_FEATURES), np.float32)
    lengths = rng.integers(10, T + 1, n)
    for i, L in enumerate(lengths):
        X[i, :L, :102] = rng.normal(0, 1, (L, 102))
        X[i, :L, 102] = 0
        X[i, :L, 103] = 1  # right hand present
        X[i, :L, 18:60] = 0  # left hand missing -> must be exactly 0
    labels = np.arange(n) % n_classes
    np.savez_compressed(
        folder / f"{split}.npz",
        X=X,
        lengths=lengths.astype(np.int64),
        labels=labels.astype(np.int64),
        video_ids=np.array([f"{split}{i}" for i in range(n)]),
        glosses=np.array([f"word{label}" for label in labels]),
    )


# ------------------------------------------------------------ preprocessing
def test_trim_removes_resting_frames():
    t = pp.trim(make_raw(right=(10, 30)), margin=3)
    assert len(t) == 26  # frames 7..32: hands 10..29 plus 3 on each side


def test_trim_keeps_everything_near_the_edges():
    assert len(pp.trim(make_raw(T=20, right=(1, 19)), margin=3)) == 20


def test_trim_without_hands_returns_none():
    assert pp.trim(make_raw(right=None)) is None


def test_normalize_shape_type_and_no_nan():
    f = pp.normalize(make_raw())
    assert f.shape == (50, pp.N_FEATURES) and f.dtype == np.float32
    assert np.isfinite(f).all()


def test_normalize_ignores_position_and_zoom():
    x = make_raw(left=(15, 25))
    a = pp.normalize(x)
    b = pp.normalize(move_and_zoom(x, 1.7, np.array([0.1, -0.2], np.float32)))
    assert np.allclose(a, b, atol=1e-4)


def test_missing_hand_is_exact_zero_and_flagged():
    f = pp.normalize(make_raw(right=(10, 30), left=None))
    assert np.all(f[:, 18:60] == 0) and np.all(f[:, 102] == 0)  # left hand never there
    assert np.all(f[:10, 60:102] == 0) and np.all(f[30:, 60:102] == 0)  # right hand only in 10..29
    assert np.all(f[10:30, 103] == 1) and np.all(f[:10, 103] == 0)


def test_lost_pose_frames_do_not_break_normalisation():
    x = make_raw()
    x[5, :132] = 0  # the body was lost in one frame
    f = pp.normalize(x)
    assert np.isfinite(f).all() and f.shape[0] == 50


def test_normalize_without_shoulders_returns_none():
    x = make_raw()
    x[:, :132] = 0
    assert pp.normalize(x) is None


def test_fix_length_pads_with_zeros():
    f = np.ones((30, pp.N_FEATURES), np.float32)
    out, length = pp.fix_length(f, 80)
    assert out.shape == (80, pp.N_FEATURES) and length == 30
    assert np.all(out[:30] == 1) and np.all(out[30:] == 0)


def test_fix_length_resamples_long_clips():
    f = np.arange(200, dtype=np.float32)[:, None] * np.ones((1, pp.N_FEATURES), np.float32)
    out, length = pp.fix_length(f, 80)
    assert out.shape == (80, pp.N_FEATURES) and length == 80
    assert out[0, 0] == 0 and out[-1, 0] == 199 and np.all(np.diff(out[:, 0]) > 0)


def test_prepare_clip_reasons():
    assert pp.prepare_clip(make_raw(right=None)) == (None, "no_hand")
    assert pp.prepare_clip(make_raw(right=(10, 13)), margin=0, min_len=8) == (None, "too_short")
    f, why = pp.prepare_clip(make_raw())
    assert why is None and f.shape[1] == pp.N_FEATURES


# ------------------------------------------------------------------ metrics
def test_topk_accuracy():
    logits = np.array(
        [[3, 1, 0, 0, 0, 0], [0, 1, 3, 0, 0, 0], [0, 0, 0, 0, 1, 3], [1, 2, 0, 0, 0, 0]], float
    )
    y = np.array([0, 1, 5, 1])
    assert metrics.topk_accuracy(logits, y, 1) == 0.75
    assert metrics.topk_accuracy(logits, y, 2) == 1.0


def test_per_class_accuracy_and_confusions():
    y, pred = np.array([0, 1, 5, 1]), np.array([0, 2, 5, 1])
    pc = metrics.per_class_accuracy(y, pred)
    assert pc[0] == (1.0, 1) and pc[1] == (0.5, 2) and pc[5] == (1.0, 1)
    assert metrics.top_confusions(y, pred) == [((1, 2), 1)]


def test_accuracy_by_group():
    res = metrics.accuracy_by_group(["a", "a", "b", "b", "b"], [1, 1, 2, 2, 2], [1, 0, 2, 2, 2])
    assert res == {"a": (2, 0.5), "b": (3, 1.0)}


# -------------------------------------------------------------- experiments
def write_history(folder, best_acc):
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / "history.csv", "w", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "epoch",
                "train_loss",
                "train_acc",
                "val_loss",
                "val_acc",
                "val_top5",
                "lr",
            ],
        )
        w.writeheader()
        for e, acc in enumerate([0.1, best_acc, best_acc - 0.05], 1):
            w.writerow(
                {
                    "epoch": e,
                    "train_loss": 2,
                    "train_acc": 0.9,
                    "val_loss": 3 - acc,
                    "val_acc": acc,
                    "val_top5": 0.8,
                    "lr": 1e-3,
                }
            )


def test_experiments_best_row_and_summary(tmp_path):
    import wlasl_experiments as ex

    write_history(tmp_path / "gru_s0", 0.40)
    write_history(tmp_path / "gru_s1", 0.50)
    write_history(tmp_path / "cnn_s0", 0.60)
    assert ex.best_row(tmp_path / "gru_s0")["epoch"] == 2
    rows = ex.collect_val(["gru", "cnn"], [0, 1], tmp_path)
    assert len(rows) == 3  # cnn seed 1 does not exist and is skipped
    table = ex.summarize(rows)
    assert [t["setting"] for t in table] == ["cnn", "gru"]  # sorted best first
    gru = table[1]
    assert (
        gru["runs"] == 2
        and gru["top1_mean"] == pytest.approx(0.45)
        and gru["top1_std"] == pytest.approx(0.0707, abs=1e-3)
    )


# ----------------------------------------------------------------- evaluate
def test_plot_curves_picks_the_best_epoch(tmp_path):
    pytest.importorskip("matplotlib")
    import wlasl_evaluate as evaluate

    write_history(tmp_path, 0.55)
    best = evaluate.plot_curves(tmp_path)
    assert best["epoch"] == 2 and (tmp_path / "curves.png").exists()


def test_evaluate_with_source_breakdown(tmp_path, monkeypatch):
    import wlasl_evaluate as evaluate

    write_split(tmp_path, "val", 8)
    meta = tmp_path / "meta.csv"
    meta.write_text(
        "video_id,source\n" + "\n".join(f"val{i},{'a' if i < 5 else 'b'}" for i in range(8))
    )
    y = np.load(tmp_path / "val.npz", allow_pickle=True)["labels"]
    logits = np.eye(10)[y] * 5.0  # a perfect model
    monkeypatch.setattr(
        evaluate,
        "predict",
        lambda run, processed, split, ckpt="best.pt": (
            logits,
            y,
            {"model": "gru", "epoch": 1},
            np.array([f"val{i}" for i in range(8)]),
        ),
    )
    res = evaluate.evaluate("run", str(tmp_path), "val", meta=str(meta))
    assert res["top1"] == 1.0 and res["top5"] == 1.0
    assert res["by_source"] == [("a", 5, 1.0), ("b", 3, 1.0)]


# ------------------------------------------------------------------ predict
def test_predict_bbox_helpers(tmp_path):
    cv2 = pytest.importorskip("cv2")
    import wlasl_inference as predict

    assert predict.parse_bbox("1,2,3,4") == (1, 2, 3, 4)
    with pytest.raises(ValueError):
        predict.parse_bbox("1,2,3")
    path = tmp_path / "v.mp4"
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25, (640, 480))
    for _ in range(3):
        vw.write(np.zeros((480, 640, 3), np.uint8))
    vw.release()
    assert predict.default_bbox(path) == (104, 0, 536, 480)  # centre crop, width = 0.9 x height
    with pytest.raises(ValueError):
        predict.default_bbox(tmp_path / "missing.mp4")


# ------------------------------------------------------- models (PyTorch)
@pytest.mark.parametrize("name", ["gru", "cnn", "transformer"])
def test_models_shape_padding_and_gradients(name):
    torch = pytest.importorskip("torch")
    from wlasl_models import build_model

    torch.manual_seed(0)
    m = build_model(name, n_features=pp.N_FEATURES, n_classes=10).eval()
    x, L = torch.randn(4, 40, pp.N_FEATURES), torch.tensor([40, 25, 10, 3])
    out = m(x, L)
    assert out.shape == (4, 10)
    x2 = x.clone()
    x2[1, 25:], x2[2, 10:], x2[3, 3:] = (
        torch.randn(15, pp.N_FEATURES) * 5,
        torch.randn(30, pp.N_FEATURES) * 5,
        torch.randn(37, pp.N_FEATURES) * 5,
    )
    assert torch.allclose(m(x2, L), out, atol=1e-5), "padding changes the output"
    m.train()
    torch.nn.functional.cross_entropy(m(x, L), torch.tensor([0, 1, 2, 3])).backward()
    assert all(p.grad is not None for p in m.parameters())


def test_build_model_rejects_unknown_name():
    pytest.importorskip("torch")
    from wlasl_models import build_model

    with pytest.raises(ValueError):
        build_model("lstm")


# ------------------------------------------------------ dataset (PyTorch)
def test_dataset_item_shapes_and_labels(tmp_path):
    pytest.importorskip("torch")
    import wlasl_dataset as dataset

    write_split(tmp_path, "train", 12)
    ds = dataset.SignDataset("train", str(tmp_path))
    x, length, label = ds[3]
    assert (
        tuple(x.shape) == (30, pp.N_FEATURES)
        and int(length) == ds.lengths[3]
        and int(label) == ds.labels[3]
    )


def test_mirror_twice_is_identity_and_swaps_hands():
    pytest.importorskip("torch")
    import wlasl_dataset as dataset

    f = make_raw(T=20, right=(0, 20))
    feats = pp.normalize(f)
    m = dataset.mirror(feats)
    assert (
        np.all(m[:, 60:102] == 0) and np.all(m[:, 102] == 1) and np.all(m[:, 103] == 0)
    )  # right hand became the left
    assert np.array_equal(dataset.mirror(m), feats)


def test_augmentation_keeps_missing_hands_zero():
    pytest.importorskip("torch")
    import wlasl_dataset as dataset

    feats = pp.normalize(make_raw(right=(5, 40), left=(20, 30)))
    rng = np.random.default_rng(0)
    cfg = dataset.AugConfig(mirror_p=0.5, p_hand_drop=0.2)
    for _ in range(30):
        g = dataset.augment(feats, rng, cfg)
        assert np.isfinite(g).all() and g.shape[1] == pp.N_FEATURES
        for lo, hi, flag in ((18, 60, 102), (60, 102, 103)):
            assert np.all(g[g[:, flag] == 0, lo:hi] == 0)


def test_final_loader_uses_train_and_val_but_never_test(tmp_path):
    pytest.importorskip("torch")
    import wlasl_dataset as dataset

    write_split(tmp_path, "train", 12, seed=1)
    write_split(tmp_path, "val", 5, seed=2)
    write_split(tmp_path, "test", 4, seed=3)
    loader, n_classes = dataset.make_final_loader(str(tmp_path), 4)
    ids = set(map(str, loader.dataset.video_ids))
    assert len(loader.dataset) == 17 and n_classes == 4
    assert not any(i.startswith("test") for i in ids)
