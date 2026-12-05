from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from streamlit_app.adapters.base import RecognitionAdapter
from streamlit_app.adapters.isharah500 import Isharah500Adapter
from streamlit_app.adapters.karsl import KArSLAdapter
from streamlit_app.adapters.sign_language import ContinuousBiLSTMAdapter
from streamlit_app.adapters.wlasl import WLASLAdapter


@dataclass(frozen=True)
class ModelSpec:
    id: str
    name: str
    language: str
    dataset: str
    task: str
    architecture: str
    input_kind: str
    modes: tuple[str, ...]
    state: str
    evaluation: str
    limitation: str
    factory: Callable[[], RecognitionAdapter]
    runtime: tuple[str, ...] = ()
    model_size: str = "Not documented"


MODELS = (
    ModelSpec("isharah500_sli", "SLI Phone V1", "Saudi Sign Language (SASL)", "Isharah-500",
              "Continuous recognition", "Phone V1 + CTC; Exact decoding / temporal TTA", "video",
              ("greedy", "exact", "tta"), "Requires model assets", "40-sample final test: 67.5% exact sentence accuracy; GER 26.67%.",
              "490 known sentences; 24.86 s/sample average in documented evaluation; pretrained overlap not verified.", Isharah500Adapter,
              ("Python 3.12", "MediaPipe 0.10.21", "OpenCV 4.11", "ONNX Runtime 1.32", "NumPy 1.26.4"),
              "17.1 MiB local ONNX asset; Git-ignored"),
    ModelSpec("arabsign_bilstm", "ArabSign BiLSTM-CTC", "ArSL · Saudi / Pan-Arab dataset", "ArabSign",
              "Continuous recognition", "2-layer bidirectional LSTM + CTC", "video", (), "Requires model assets",
              "Evaluation report documents a 5-epoch experiment; see report for split and protocol.",
              "No checkpoint is present in this checkout; reported results are from a technical report.",
              lambda: ContinuousBiLSTMAdapter("arabsign", "ar", "arabsign_bilstm"),
              ("PyTorch", "OpenCV", "MediaPipe Tasks", "NumPy")),
    ModelSpec("how2sign_bilstm", "How2Sign BiLSTM-CTC", "American Sign Language (ASL)", "How2Sign",
              "Continuous recognition", "2-layer bidirectional LSTM + CTC", "video", (), "Requires model assets",
              "Evaluation report documents a 5-epoch experiment; see report for split and protocol.",
              "No checkpoint is present in this checkout; official split has documented signer overlap.",
              lambda: ContinuousBiLSTMAdapter("how2sign", "en", "how2sign_bilstm"),
              ("PyTorch", "OpenCV", "MediaPipe Tasks", "NumPy")),
    ModelSpec("karsl_502", "SignCNN502", "Arabic Sign Language (KArSL corpus)", "KArSL-502",
              "Isolated sign recognition", "1D temporal CNN (32 × 150 features)", "pose", (), "Research only",
              "Primary restricted test subset: 24,536 examples / 500 true classes; 52.52% top-1, 74.29% top-5.",
              "All outputs are uncertain under the frozen policy; .pose input only. Not continuous translation or ESL.", KArSLAdapter,
              ("Python 3.12", "PyTorch", "NumPy", "pose-format 0.15.0"), "2.215 MiB selected CNN checkpoint"),
    ModelSpec("wlasl_2000", "WLASL-2000 baseline", "American Sign Language (ASL)", "WLASL-2000",
              "Isolated sign recognition", "Transformer (final evaluation report)", "video", (), "Requires model assets",
              "Result tables are present; interpret with the recorded checkpoint and test protocol.",
              "No checkpoint is present in this checkout; reference pipeline, not platform-ready.", WLASLAdapter,
              ("PyTorch", "OpenCV", "MediaPipe", "NumPy")),
)


def inventory() -> list[tuple[ModelSpec, RecognitionAdapter, bool, tuple[str, ...]]]:
    rows = []
    for spec in MODELS:
        adapter = spec.factory()
        ready = adapter.readiness()
        state = ready.ready and spec.state != "Research only"
        rows.append((spec, adapter, state, ready.missing))
    return rows


def get_model(model_id: str) -> tuple[ModelSpec, RecognitionAdapter, bool, tuple[str, ...]]:
    for row in inventory():
        if row[0].id == model_id:
            return row
    raise KeyError(f"Unknown model: {model_id}")
