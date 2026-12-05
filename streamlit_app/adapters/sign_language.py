from __future__ import annotations

from importlib.util import find_spec
from pathlib import Path
from typing import Any

from .base import Readiness, RecognitionAdapter


ROOT = Path(__file__).resolve().parents[2]


class ContinuousBiLSTMAdapter(RecognitionAdapter):
    def __init__(self, dataset: str, language: str, model_id: str):
        self.dataset = dataset
        self.language = language
        self.model_id = model_id
        self.checkpoint = ROOT / "ml" / "sign_language" / "artifacts" / dataset / "best_model.pth"
        self.vocab = ROOT / "ml" / "sign_language" / "artifacts" / dataset / "vocab.json"

    def readiness(self) -> Readiness:
        missing = [str(path.relative_to(ROOT)) for path in (self.checkpoint, self.vocab) if not path.is_file()]
        missing.extend(f"Python package: {name}" for name in ("torch", "cv2", "mediapipe", "numpy")
                       if find_spec(name) is None)
        return Readiness(not missing, tuple(missing))

    def predict(self, input_path: Path, mode: str | None = None) -> dict[str, Any]:
        from ml.sign_language.src.inference import load_model

        predictor = load_model(checkpoint_path=self.checkpoint, vocab_path=self.vocab, language=self.language)
        result = predictor.predict(input_path)
        if not result.get("success"):
            raise ValueError(result.get("error", "Recognition failed."))
        return result
