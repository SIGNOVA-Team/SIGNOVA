from __future__ import annotations

import json
from pathlib import Path
import subprocess
from typing import Any

from .base import Readiness, RecognitionAdapter
from streamlit_app.services.runtime import ROOT, probe_runtime, runtime_python


ASSET_DIR = ROOT / "isharah500" / "sli_recognition"
MODEL_FILES = ("sli-sentences-phone-v1.onnx", "vocab.json", "face_idx.json", "conventions.json")


class Isharah500Adapter(RecognitionAdapter):
    model_id = "isharah500_sli"

    def readiness(self) -> Readiness:
        missing = [str(Path("isharah500/sli_recognition") / name) for name in MODEL_FILES
                   if not (ASSET_DIR / name).is_file()]
        missing.extend(probe_runtime(("cv2", "mediapipe", "onnxruntime", "numpy")))
        return Readiness(not missing, tuple(missing))

    def predict(self, input_path: Path, mode: str | None = None) -> dict[str, Any]:
        python = runtime_python()
        command = [str(python), "-m", "isharah500.sli_recognition.signova_recognizer",
                   str(input_path), "--mode", mode or "tta"]
        completed = subprocess.run(command, cwd=ROOT, capture_output=True, text=True,
                                   timeout=900, check=False)
        if completed.returncode:
            detail = completed.stderr.strip() or completed.stdout.strip()
            raise RuntimeError(detail or "Isharah recognition process failed.")
        try:
            return json.loads(completed.stdout)
        except json.JSONDecodeError as exc:
            raise RuntimeError("Isharah runtime returned an invalid result payload.") from exc
