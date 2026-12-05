from __future__ import annotations

from importlib.util import find_spec
from pathlib import Path
from typing import Any

from .base import Readiness, RecognitionAdapter

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "karsl" / "ml" / "artifacts"


class KArSLAdapter(RecognitionAdapter):
    model_id = "karsl_502"

    def readiness(self) -> Readiness:
        expected = (ARTIFACTS / "cnn" / "best_cnn_502_pass_v1.pt",
                    ARTIFACTS / "cnn" / "calibration_config.json",
                    ARTIFACTS / "labels_mapping.json")
        missing = [str(path.relative_to(ROOT)) for path in expected if not path.is_file()]
        missing.extend(f"Python package: {name}" for name in ("torch", "numpy", "pose_format")
                       if find_spec(name) is None)
        return Readiness(not missing, tuple(missing))

    def predict(self, input_path: Path, mode: str | None = None) -> dict[str, Any]:
        from karsl.ml.scripts.signova_predict_502 import KArSL502Predictor

        predictor = KArSL502Predictor()
        result = predictor.predict_pose_file(input_path, top_k=5)
        result["status"] = "research_candidate" if result.get("uncertain") else result.get("status")
        result["confirmed"] = False
        return result
