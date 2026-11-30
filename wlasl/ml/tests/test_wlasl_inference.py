"""
Tests of the prediction API: the result format, the errors, that a model file loads and gives the same
answer twice, and that serving uses exactly the preprocessing that built the training data.
Tests that need PyTorch or the real data/model are skipped when those are missing.
"""

import json
from pathlib import Path

import numpy as np
import pytest
import wlasl_inference as inference
import wlasl_preprocessing as pp

ML_ROOT = Path(__file__).resolve().parents[1]


def fake_raw(frames=50, hands=(10, 30), seed=0):
    """Raw keypoints (frames, 258): shoulders in place, a right hand in the given frame range."""
    rng = np.random.default_rng(seed)
    x = np.zeros((frames, 258), np.float32)
    x[:, 11 * 4 : 11 * 4 + 4] = [0.65, 0.5, 0, 1]
    x[:, 12 * 4 : 12 * 4 + 4] = [0.35, 0.5, 0, 1]
    x[:, 0:2] = [0.5, 0.25]
    if hands:
        a, b = hands
        x[a:b, 195:258] = rng.uniform(0.2, 0.8, (b - a, 63))
    return x


# ----------------------------------------------------------- result format
def test_build_result_is_sorted_json_and_consistent():
    names = {0: "book", 1: "drink", 2: "candy", 3: "before"}
    r = inference.build_result([0.1, 3.0, 1.0, 0.5], names, top_k=3, n_frames_used=40)
    assert r["status"] == "ok" and r["text"] == "drink" and r["language"] == "ASL"
    assert [t["gloss"] for t in r["top_k"]] == ["drink", "candy", "before"]
    confs = [t["confidence"] for t in r["top_k"]]
    assert confs == sorted(confs, reverse=True) and r["confidence"] == confs[0]
    assert 0 < sum(confs) <= 1.0001
    assert r["n_frames_used"] == 40 and r["warnings"] == []
    json.dumps(r)  # must be serialisable for the backend


def test_build_result_handles_unknown_labels_and_small_vocabularies():
    r = inference.build_result([1.0, 2.0], {}, top_k=5)
    assert len(r["top_k"]) == 2 and r["text"] == "1"


def test_error_result_has_the_same_keys_as_ok_result():
    ok = inference.build_result([1.0, 0.0], {0: "a", 1: "b"})
    err = inference.error_result("no_hand")
    assert set(ok) <= set(err) | {"top_k"} and err["status"] == "error"
    assert err["text"] is None and err["top_k"] == [] and "hand" in err["message"].lower()
    json.dumps(err)


# ------------------------------------------- train == serve preprocessing
def test_serving_function_equals_the_training_steps():
    raw = fake_raw()
    x, length, why = pp.clip_to_model_input(raw, 80)
    feats, _ = pp.prepare_clip(raw)
    y, length2 = pp.fix_length(feats, 80)
    assert why is None and length == length2 and np.array_equal(x, y)


def test_serving_drops_the_same_clips_as_training():
    assert pp.clip_to_model_input(fake_raw(hands=None), 80)[2] == "no_hand"
    assert pp.clip_to_model_input(fake_raw(hands=(10, 13)), 80, margin=0)[2] == "too_short"


def test_processed_arrays_equal_the_serving_path_on_real_data():
    """If the real data is present: rebuild some training rows from the raw keypoints and compare."""
    npz = ML_ROOT / "processed" / "train.npz"
    kp_dir = ML_ROOT / "kp2000" / "keypoints"
    if not npz.exists() or not kp_dir.exists():
        pytest.skip("processed/ and kp2000/ are not here")
    cfg_file = ML_ROOT / "processed" / "config.json"
    cfg = json.loads(cfg_file.read_text()) if cfg_file.exists() else {}
    d = np.load(npz, allow_pickle=True)
    checked = 0
    for i, vid in enumerate(d["video_ids"][:30]):
        f = kp_dir / f"{vid}.npy"
        if not f.exists():
            continue
        x, length, _ = pp.clip_to_model_input(
            np.load(f),
            d["X"].shape[1],
            cfg.get("margin", pp.DEFAULT_MARGIN),
            cfg.get("min_len", pp.DEFAULT_MIN_LEN),
        )
        assert x is not None and length == d["lengths"][i] and np.array_equal(x, d["X"][i])
        checked += 1
    if checked == 0:
        pytest.skip("no keypoint file found for the first training rows")


# --------------------------------------------------- video helpers (OpenCV)
def test_bbox_helpers(tmp_path):
    cv2 = pytest.importorskip("cv2")
    assert inference.parse_bbox("1, 2,3,4") == (1, 2, 3, 4)
    with pytest.raises(ValueError):
        inference.parse_bbox("1,2,3")
    video = tmp_path / "v.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 25, (640, 480))
    for _ in range(3):
        writer.write(np.zeros((480, 640, 3), np.uint8))
    writer.release()
    assert inference.default_bbox(video) == (104, 0, 536, 480)


# ------------------------------------------------- the model file (PyTorch)
def save_tiny_model(path, pre=None, n_classes=6):
    import torch
    from wlasl_models import build_model

    torch.manual_seed(0)
    cfg = {
        "n_features": pp.N_FEATURES,
        "n_classes": n_classes,
        "hidden": 32,
        "layers": 1,
        "dropout": 0.1,
    }
    model = build_model("transformer", **cfg)
    torch.save(
        {
            "model": "transformer",
            "config": cfg,
            "state_dict": model.state_dict(),
            "epoch": 1,
            "max_len": 40,
            "label_names": {i: f"word{i}" for i in range(n_classes)},
            "trained_on": "synthetic",
            "n_clips": 0,
            "dataset": "TEST",
            "preprocess": pre or pp.preprocess_config(40),
        },
        path,
    )


def test_predictor_loads_and_is_deterministic(tmp_path):
    pytest.importorskip("torch")
    save_tiny_model(tmp_path / "final.pt")
    predictor = inference.WLASLPredictor(tmp_path / "final.pt")
    a = predictor.predict_keypoints(fake_raw(), top_k=3)
    b = predictor.predict_keypoints(fake_raw(), top_k=3)
    assert a == b and a["status"] == "ok" and a["dataset"] == "TEST" and len(a["top_k"]) == 3
    assert a["text"].startswith("word") and a["n_frames_used"] == 26
    json.dumps(a)


def test_predictor_gives_an_error_result_instead_of_crashing(tmp_path):
    pytest.importorskip("torch")
    save_tiny_model(tmp_path / "final.pt")
    predictor = inference.WLASLPredictor(tmp_path / "final.pt")
    assert predictor.predict_keypoints(fake_raw(hands=None))["error_code"] == "no_hand"
    with pytest.raises(ValueError):
        predictor.predict_keypoints(np.zeros((10, 100)))


def test_predictor_refuses_a_model_with_another_feature_layout(tmp_path):
    pytest.importorskip("torch")
    bad = pp.preprocess_config(40)
    bad["pose_keep"] = [0, 1, 2]
    save_tiny_model(tmp_path / "final.pt", pre=bad)
    with pytest.raises(ValueError):
        inference.WLASLPredictor(tmp_path / "final.pt")


def test_missing_video_raises(tmp_path):
    pytest.importorskip("torch")
    save_tiny_model(tmp_path / "final.pt")
    with pytest.raises(FileNotFoundError):
        inference.WLASLPredictor(tmp_path / "final.pt").predict_video(tmp_path / "nope.mp4")


def test_the_real_model_in_artifacts_loads_and_predicts():
    pytest.importorskip("torch")
    try:
        path = inference.default_model_path()
    except FileNotFoundError:
        pytest.skip("no final.pt in artifacts/ yet")
    predictor = inference.WLASLPredictor(path)
    result = predictor.predict_keypoints(fake_raw(frames=60, hands=(10, 50)), top_k=5)
    assert result["status"] == "ok" and len(result["top_k"]) == 5
    assert len(predictor.names) == predictor.n_classes
