from pathlib import Path
import argparse
import json

import cv2
import numpy as np
from tqdm import tqdm

from . import feats as F
from .holistic_extractor import HolisticExtractor
from . import ctc_decoder as C


class SignovaRecognizer:

    MODES = ("greedy", "exact", "tta")

    def __init__(self, mode="tta"):

        if mode not in self.MODES:
            raise ValueError(f"Invalid mode: {mode}")

        self.mode = mode

    def predict_features(self, features, fps=30):

        x = np.asarray(features, dtype=np.float32)

        if x.ndim != 2 or x.shape[1] != 356:
            raise ValueError("Expected (T, 356) features")

        if not len(x) or not np.isfinite(x).all():
            raise ValueError("Invalid features")

        if fps <= 0:
            raise ValueError("Invalid FPS")

        timestamps = np.arange(len(x)) * 1000.0 / fps

        x = F.resample(x, timestamps)

        return self.predict_sf1(x)

    def predict_sf1(self, x):

        x = np.asarray(x, dtype=np.float32)

        if x.ndim != 2 or x.shape[1] != 356:
            raise ValueError("Expected (T, 356) features")

        if not len(x) or not np.isfinite(x).all():
            raise ValueError("Invalid features")

        def infer(speed):

            z = x

            if speed != 1.0:

                timestamps = (
                    np.arange(len(x)) * 1000.0
                    / (15 * speed)
                )

                z = F.resample(x, timestamps)

            lp = C.session.run(
                None,
                {
                    C.session.get_inputs()[0].name:
                    z[None].astype(np.float32)
                }
            )[0][0].astype(np.float64)

            lp -= np.logaddexp.reduce(
                lp, axis=-1, keepdims=True
            )

            return lp

        base = infer(1.0)

        ids, _ = C.greedy(base)

        raw = " ".join(
            C.glosses[i - 1] for i in ids
        )

        alternatives = []

        if self.mode == "greedy":

            gloss = raw

        else:

            scores = [C.ctc_scores(base)]

            if self.mode == "tta":

                for speed in [0.8, 1.2]:

                    scores.append(
                        C.ctc_scores(infer(speed))
                    )

            fused = (
                np.logaddexp.reduce(
                    np.stack(scores), axis=0
                ) - np.log(len(scores))
            )

            valid = np.flatnonzero(
                np.isfinite(fused)
            )

            if not len(valid):

                gloss = raw

            else:

                order = valid[
                    np.argsort(fused[valid])[::-1]
                ][:3]

                for i in order:

                    sentence = " ".join(
                        C.valid_candidates[i]
                    )

                    alternatives.append({
                        "gloss": sentence,
                        "ctc_log_score": float(fused[i])
                    })

                gloss = alternatives[0]["gloss"]

        return {
            "mode": self.mode,
            "raw_gloss": raw,
            "gloss": gloss,
            "text": C.train_lookup.get(gloss, gloss),
            "alternatives": alternatives,
            "model_frames": len(x)
        }

    def predict_folder(self, folder, fps=30):

        paths = sorted(Path(folder).glob("*.jpg"))

        if not paths:
            raise ValueError("No JPG frames found")

        extractor = HolisticExtractor()
        features = []

        try:

            for path in tqdm(paths, desc="Extracting"):

                image = cv2.imread(str(path))

                if image is None:
                    raise ValueError(f"Invalid frame: {path}")

                features.append(
                    extractor.extract(image)
                )

        finally:
            extractor.close()

        result = self.predict_features(features, fps)

        result["frames"] = len(features)

        return result

    def predict_video(self, path):

        cap = cv2.VideoCapture(str(path))

        if not cap.isOpened():
            raise ValueError("Cannot open video")

        extractor = None
        features = []

        try:

            fps = cap.get(cv2.CAP_PROP_FPS)

            if not np.isfinite(fps) or fps <= 0:
                raise ValueError("Invalid video FPS")

            extractor = HolisticExtractor()

            while True:

                ok, frame = cap.read()

                if not ok:
                    break

                features.append(
                    extractor.extract(frame)
                )

        finally:

            cap.release()

            if extractor is not None:
                extractor.close()

        result = self.predict_features(features, fps)

        result["frames"] = len(features)

        return result


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("input")
    parser.add_argument("--fps", type=float, default=30)

    parser.add_argument(
        "--mode",
        choices=SignovaRecognizer.MODES,
        default="tta"
    )

    args = parser.parse_args()

    model = SignovaRecognizer(mode=args.mode)

    path = Path(args.input)

    if path.is_dir():

        result = model.predict_folder(path, args.fps)

    else:

        result = model.predict_video(path)

    print(
        json.dumps(
            result,
            ensure_ascii=False,
            indent=2
        )
    )
