"""
Inference API of the WLASL sign recogniser (isolated word recognition).

Public functions (the contract is described in the README of this folder):

    from wlasl_inference import predict_video, predict_keypoints

    result = predict_video("sign.mp4", top_k=5, bbox=None)
    result = predict_keypoints(raw_keypoints)        # numpy array (frames, 258)

Both return a plain dict that is always JSON-serialisable:

    {"status": "ok", "language": "ASL", "dataset": "WLASL2000",
     "text": "drink", "confidence": 0.927,
     "top_k": [{"gloss": "drink", "label": 17, "confidence": 0.927}, ...],
     "n_frames_used": 54, "hand_frac": 0.46, "bbox": [x1, y1, x2, y2], "warnings": []}

or, when the clip cannot be used (no hand, too short, unreadable video):

    {"status": "error", "error_code": "no_hand", "message": "...", "text": None,
     "confidence": 0.0, "top_k": [], "warnings": []}

The preprocessing is NOT re-implemented here: it is preprocessing.clip_to_model_input, the same
function family that built the training arrays, and the model file stores the preprocessing
definition it was trained with (checked when the model is loaded).
"""

import sys
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import wlasl_preprocessing as pp  # noqa: E402

ARTIFACTS = SRC.parent / "artifacts"
MODEL_CANDIDATES = [
    ARTIFACTS / name / "final.pt" for name in ("wlasl2000", "wlasl1000", "wlasl300", "wlasl100")
]
LANGUAGE = "ASL"
LOW_HAND_FRAC = 0.2

ERROR_MESSAGES = {
    "no_hand": "No hand was detected in the video (is the signer inside the crop?).",
    "too_short": "The signing part of the video is too short.",
    "no_pose": "The shoulders were not detected.",
    "unreadable_video": "The video could not be read.",
}


# ------------------------------------------------------------------ helpers
def default_model_path():
    """The largest model that exists in artifacts/ (wlasl2000 > wlasl1000 > wlasl300 > wlasl100)."""
    for path in MODEL_CANDIDATES:
        if path.exists():
            return path
    raise FileNotFoundError(
        f"no final.pt found in {ARTIFACTS}/<wlasl100|wlasl300|wlasl1000|wlasl2000>/"
    )


def parse_bbox(text):
    parts = [int(v) for v in str(text).split(",")]
    if len(parts) != 4:
        raise ValueError("bbox needs 4 numbers: x1,y1,x2,y2")
    return tuple(parts)


def default_bbox(video):
    """Centre crop with the shape of a typical training crop (width about 0.9 x height)."""
    import cv2

    cap = cv2.VideoCapture(str(video))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    if w <= 0 or h <= 0:
        raise ValueError(f"cannot open the video: {video}")
    cw = min(w, int(0.9 * h))
    x1 = (w - cw) // 2
    return (x1, 0, x1 + cw, h)


def keypoints_from_video(video, bbox):
    """MediaPipe Holistic keypoints (frames, 258) of the whole video, cropped with bbox."""
    from wlasl_extract import extract_clip  # needs mediapipe

    raw, hand_frac, err = extract_clip(str(video), 0, -1, bbox, 5, None)
    if err:
        raise ValueError(f"could not read keypoints from the video ({err})")
    return raw, hand_frac


def build_result(logits, names, top_k=5, **extra):
    """Scores of all classes -> the result dict (softmax, sorted, JSON friendly)."""
    logits = np.asarray(logits, dtype=np.float64)
    e = np.exp(logits - logits.max())
    p = e / e.sum()
    order = np.argsort(-p)[: max(1, min(int(top_k), len(p)))]
    top = [
        {
            "gloss": names.get(int(i), str(int(i))),
            "label": int(i),
            "confidence": round(float(p[i]), 4),
        }
        for i in order
    ]
    result = {
        "status": "ok",
        "language": LANGUAGE,
        "text": top[0]["gloss"],
        "confidence": top[0]["confidence"],
        "top_k": top,
        "warnings": [],
    }
    result.update(extra)
    return result


def error_result(code, **extra):
    result = {
        "status": "error",
        "language": LANGUAGE,
        "error_code": code,
        "message": ERROR_MESSAGES.get(code, str(code)),
        "text": None,
        "confidence": 0.0,
        "top_k": [],
        "warnings": [],
    }
    result.update(extra)
    return result


# ---------------------------------------------------------------- predictor
class WLASLPredictor:
    """Loads a final.pt once; predict_video / predict_keypoints can then be called many times."""

    def __init__(self, model_path=None, device="cpu"):
        import torch
        from wlasl_models import build_model

        path = Path(model_path) if model_path else default_model_path()
        ck = torch.load(path, map_location=device, weights_only=True)
        pre = ck.get("preprocess") or pp.preprocess_config(ck["max_len"])
        if (
            list(pre.get("pose_keep", pp.POSE_KEEP)) != list(pp.POSE_KEEP)
            or int(pre.get("n_features", pp.N_FEATURES)) != pp.N_FEATURES
        ):
            raise ValueError(
                "the model was trained with a different feature layout than wlasl_preprocessing.py"
            )
        if int(pre.get("version", pp.PREPROCESS_VERSION)) != pp.PREPROCESS_VERSION:
            raise ValueError(
                "the model was trained with another preprocessing version; "
                "use the matching code version or retrain"
            )
        self.max_len = int(pre["max_len"])
        self.margin = int(pre.get("margin", pp.DEFAULT_MARGIN))
        self.min_len = int(pre.get("min_len", pp.DEFAULT_MIN_LEN))
        self.names = {int(k): str(v) for k, v in ck["label_names"].items()}
        self.dataset = ck.get("dataset", "WLASL")
        self.n_classes = int(ck["config"]["n_classes"])
        model = build_model(ck["model"], **ck["config"])
        model.load_state_dict(ck["state_dict"])
        self.model = model.to(device).eval()
        self.device = device
        self.path = str(path)
        self._torch = torch

    def predict_keypoints(self, keypoints, top_k=5, **extra):
        raw = np.asarray(keypoints, dtype=np.float32)
        if raw.ndim != 2 or raw.shape[1] != 258:
            raise ValueError(f"keypoints must have shape (frames, 258), got {tuple(raw.shape)}")
        x, length, why = pp.clip_to_model_input(raw, self.max_len, self.margin, self.min_len)
        if x is None:
            return error_result(why, **extra)
        torch = self._torch
        with torch.no_grad():
            logits = self.model(torch.from_numpy(x)[None].to(self.device), torch.tensor([length]))
        return build_result(
            logits[0].cpu().numpy(),
            self.names,
            top_k,
            n_frames_used=int(length),
            dataset=self.dataset,
            **extra,
        )

    def predict_video(self, video_path, top_k=5, bbox=None):
        video_path = Path(video_path)
        if not video_path.exists():
            raise FileNotFoundError(f"video not found: {video_path}")
        bbox = tuple(bbox) if bbox else default_bbox(video_path)
        try:
            raw, hand_frac = keypoints_from_video(video_path, bbox)
        except ValueError as e:
            return error_result("unreadable_video", message=str(e), bbox=list(bbox))
        result = self.predict_keypoints(
            raw, top_k, hand_frac=round(float(hand_frac), 3), bbox=list(bbox)
        )
        if result["status"] == "ok" and hand_frac < LOW_HAND_FRAC:
            result["warnings"].append(
                "few frames with a detected hand; is the signer inside the crop?"
            )
        return result


_PREDICTORS = {}


def get_predictor(model_path=None):
    """One shared predictor per model file (loading a model takes a moment)."""
    key = str(model_path or default_model_path())
    if key not in _PREDICTORS:
        _PREDICTORS[key] = WLASLPredictor(key)
    return _PREDICTORS[key]


def predict_video(video_path, top_k=5, bbox=None, model_path=None):
    return get_predictor(model_path).predict_video(video_path, top_k=top_k, bbox=bbox)


def predict_keypoints(keypoints, top_k=5, model_path=None):
    return get_predictor(model_path).predict_keypoints(keypoints, top_k=top_k)
