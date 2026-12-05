# SIGNOVA project inventory

Audit snapshot for the `demo/signova-full-frontend` checkout. This inventory distinguishes repository code and reports from the artifacts actually present in this working tree. It does not certify a system as operational from documentation alone.

## Model and research tracks

| Component | Language / task | Code and documented interface | Assets in this checkout | Classification |
|---|---|---|---|---|
| Isharah-500 SLI Phone V1 | Saudi Sign Language (SASL); continuous sentence recognition | `isharah500/sli_recognition/signova_recognizer.py`; video input; `greedy`, `exact`, `tta`; MediaPipe Holistic V2 → 356-D SF1 → ONNX CTC model | ONNX model and accompanying assets are present locally; the ONNX file is ignored by Git. Python 3.12 worker dependencies are present in `.venv`. | Ready locally for inference integration; feature-path smoke-tested, video path untested |
| Isharah-500 original BiGRU-CTC and training experiments | Saudi Sign Language (SASL); continuous | `isharah500/src/isharah_ctc.py`, `isharah_inference.py`, training and experiment scripts | No checkpoint weight files in checkout; retained for research documentation | Experimental / requires assets |
| ArabSign BiLSTM-CTC | ArSL; dataset card describes Saudi / Pan-Arab sign language; continuous | `ml/sign_language/src/inference.py`; video or `(T,126)` keypoints; `ContinuousSignBiLSTM`, CTC greedy decoder; output gloss and translation fields when translator is available | Architecture, vocab and reports exist; `best_model.pth` absent | Requires model assets |
| How2Sign BiLSTM-CTC | American Sign Language (ASL); continuous | Same inference module with a separate language vocabulary and checkpoint path | Metadata and vocab exist; `best_model.pth` absent | Requires model assets |
| KArSL-502 SignCNN502 | Arabic Sign Language (KArSL corpus); isolated classification | `karsl/ml/scripts/signova_predict_502.py`; frozen 32×150 feature or source-compatible `.pose` input; calibrated ranking interface | Selected CNN and comparison GRU weights, label mapping and calibration JSON are present | Research only; acceptance disabled, outputs uncertain; runtime dependencies absent |
| WLASL-2000 baseline | American Sign Language (ASL); isolated word recognition | `wlasl/ml/src/wlasl_inference.py`; recorded video or keypoint input | Inference code and result tables exist; model weights absent | Research/reference only; requires assets |

The local Python 3.12 `.venv` contains the Isharah runtime packages, and its local ONNX assets pass readiness detection through the isolated worker. Model initialization and synthetic feature-input inference passed. The ONNX asset is Git-ignored and is not part of a clean clone. Video upload inference remains untested because no approved sample clip was used. The app checks assets and runtime packages before exposing a model as selectable. No checkpoint was downloaded as part of this frontend work.

## Dataset inventory

| Dataset | Language | Documented records | Task and representation | Splits / caveats |
|---|---|---:|---|---|
| Isharah-500 | Saudi Sign Language (SASL) | 7,500 samples; 15 signers (project README) | Continuous; landmark / SF1 feature pipeline | 490 known sentence candidates for the SLI system. Final SLI test subset has 40 samples. |
| ArabSign | Arabic Sign Language (ArSL) | 9,335 records | Continuous; video and 126-D hand-keypoint pipeline | Signer-independent split manifest. Project documents both 50 sentences and 98 unique glosses in different contexts. |
| How2Sign | American Sign Language (ASL) | 35,263 sentence records | Continuous; multimodal video/text/timestamps/keypoint metadata | Manifest: 31,165 train, 1,741 validation, 2,357 test. Repository QC notes signer overlap. |
| KArSL-502 | Arabic Sign Language (KArSL corpus) | 75,514 video inventory records; PASS benchmark 75,095 across 500 classes | Isolated; video metadata and external Pose representation | 502 source classes; 3 signers. Pose/video identity and label review caveats are documented. Not established as Egyptian Sign Language. |
| WLASL-2000 | American Sign Language (ASL) | 13,785 valid-link video records in `wlasl2000_ok.csv` | Isolated word recognition; video/link metadata | 2,000 classes; reference pipeline. Model weights and local media are not bundled here. |

Raw dataset media is not displayed or copied into the frontend. Counts refer to their named units and should not be compared without context.

## Verified research context

- **Isharah-500 SLI:** final test has 40 samples. Optimized exact sentence accuracy 67.5%, GER 26.67%; greedy exact sentence accuracy 50%, GER 31.52%. Candidate-constrained to 490 known sentences; original upstream pretraining overlap is not fully verified. CTC scores are not calibrated confidence.
- **KArSL-502:** restricted primary test subset contains 24,536 samples from 500 represented true classes while the model has 502 output classes. Forced-choice top-1 52.5187%, macro F1 0.485208, top-5 74.2908%. Frozen acceptance policy returns uncertain for every result (0% accepted coverage); candidate labels are unverified. Historical test exposure and source/provenance limitations are recorded in the model card.
- **ArabSign:** the five-epoch report records 15.07% validation token accuracy and 0.8493 WER over 1,500 validation samples; no model checkpoint is present.
- **How2Sign:** the five-epoch pilot report records best logged validation WER of 0.9971 over 500 samples; no model checkpoint is present.
- **WLASL:** final report records 29.03% top-1 and 54.61% top-5 on 1,650 test clips across 1,331 classes; no model checkpoint is present.

## Runtime and deployment limits

- Isharah SLI runtime is specified separately in `isharah500/sli_recognition/requirements.txt`; its model may be downloaded only through the repository's pinned downloader. An ignored copy is already present in this workspace. A clean clone needs the runtime environment and model assets before the engine is selectable.
- KArSL has a separately pinned CPU/Python 3.12 environment and separate CV requirements. It is not merged into the frontend requirements.
- ArabSign/How2Sign and WLASL have their own runtime manifests. The frontend requirements install Streamlit and NumPy 2; model-specific runtimes remain isolated.
- The frontend only calls adapters lazily after readiness passes. User uploads are written to a temporary file and deleted after inference. Session history exists only in Streamlit session state.
- No API endpoint, webcam stream, or automatic translation service is invented by the frontend.

## Backend and branch audit

- No operational REST service or backend API endpoint was found in this checkout. The recognition modules expose direct Python inference interfaces, so adapters call those interfaces (Isharah through an isolated Python worker).
- The current `demo/signova-full-frontend` branch and the local `ml/isharah500` branch both point to commit `0471dc7` in this checkout. The SLI integration code and reports are present here; no separate PR fetch was needed.
- Frontend work is confined to `streamlit_app/` on the dedicated demo branch. Root training code, dataset contents, model weights and root requirements were not modified.
