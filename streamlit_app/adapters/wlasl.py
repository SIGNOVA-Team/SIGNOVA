from __future__ import annotations

from importlib.util import find_spec
from pathlib import Path
from typing import Any

from .base import Readiness, RecognitionAdapter

ROOT = Path(__file__).resolve().parents[2]


class WLASLAdapter(RecognitionAdapter):
    model_id = "wlasl_2000"
    checkpoint = ROOT / "wlasl" / "ml" / "artifacts" / "wlasl2000" / "final.pt"

    def readiness(self) -> Readiness:
        missing = []
        if not self.checkpoint.is_file():
            missing.append(str(self.checkpoint.relative_to(ROOT)))
        missing.extend(f"Python package: {name}" for name in ("torch", "cv2", "mediapipe", "numpy")
                       if find_spec(name) is None)
        return Readiness(not missing, tuple(missing))

    def predict(self, input_path: Path, mode: str | None = None) -> dict[str, Any]:
        from wlasl.ml.src.wlasl_inference import WLASLPredictor

        return WLASLPredictor(str(self.checkpoint)).predict_video(str(input_path))
