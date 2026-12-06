# SIGNOVA — Complete Technical Documentation

<p align="center">
  <img src="assets/signova_logo.jpg" alt="SIGNOVA Logo" width="220" />
</p>

**Project:** SIGNOVA — Multimodal Bidirectional Sign Language & Assistive Communication Platform  
**Repository:** `SIGNOVA-Team/SIGNOVA`  
**Branch:** `main`  
**Python Runtime:** `>=3.12`  

---

## Table of Contents

1. [Executive Summary, Problem Statement & Team](#1-executive-summary-problem-statement--team)
2. [End-to-End System Architecture](#2-end-to-end-system-architecture)
3. [Datasets & Linguistic Governance (ADR-001)](#3-datasets--linguistic-governance-adr-001)
4. [Machine Learning & Deep Learning Tracks](#4-machine-learning--deep-learning-tracks)
   - [Track 1 & 3: Continuous Sign Recognition — ArabSign & How2Sign](#track-1--3-continuous-sign-recognition--arabsign--how2sign)
   - [Track 2: Signer-Independent Continuous ArSL — Isharah-500](#track-2-signer-independent-continuous-arsl--isharah-500)
   - [Track 4: Isolated Arabic Sign Recognition — KArSL-502](#track-4-isolated-arabic-sign-recognition--karsl-502)
   - [Track 5 (ASL Reference): Isolated American Sign Language — WLASL-2000](#track-5-asl-reference-isolated-american-sign-language--wlasl-2000)
5. [Backend Platform & Bidirectional NLP Subsystem](#5-backend-platform--bidirectional-nlp-subsystem)
6. [Web Application (`frontend/`) & Browser TTS Architecture](#6-web-application-frontend--browser-tts-architecture)
7. [Computer Vision & Streaming Contracts](#7-computer-vision--streaming-contracts)
8. [Quality Assurance, CI/CD & Automated Testing Summary](#8-quality-assurance-cicd--automated-testing-summary)
9. [Recorded Demo Video Walkthrough Script](#9-recorded-demo-video-walkthrough-script)
10. [Repository Map & Quickstart](#10-repository-map--quickstart)
11. [Current Limitations, Blockers & Roadmap](#11-current-limitations-blockers--roadmap)

---

## 1. Executive Summary, Problem Statement & Team

### Problem Statement & Mission
Deaf and Hard-of-Hearing (DHH) individuals in Egypt and the broader Arab region face daily communication barriers in healthcare, education, banking, and public services because sign language is a distinct visual-spatial language—not a word-for-word encoding of spoken Arabic. Existing commercial tools focus almost exclusively on American Sign Language (ASL) and ignore Arabic Sign Language (`ArSL`) and Egyptian Sign Language (`ESL`).

**SIGNOVA** addresses this gap with a modular, bidirectional assistive communication platform:
- **Primary Target Pair (Mission Focus):** Egyptian Sign Language (`ESL`) $\leftrightarrow$ Egyptian Arabic (`ar-EG`)
- **Secondary Language Pair:** American Sign Language (`ASL`) $\leftrightarrow$ English (`en`)
- **Research Isolation Principle (ADR-001):** Pan-Arab / Saudi / Gulf Arabic Sign Language datasets (**ArabSign**, **Isharah-500**, **KArSL-502**) are strictly tagged as Arabic Sign Language (`ArSL`) research tracks (`is_research_only=true`) and are **never** relabeled or promoted as Egyptian Sign Language (`ESL`).

### Team & Individual Contribution Matrix (6 Members)

| Member | Role | Core Ownership & Deliverables |
| :--- | :--- | :--- |
| **Mohammed Wael** | **Team Lead & Computer Vision (CV)** | Overall architecture coordination, CV landmark extraction & streaming pipeline (`cv_interface.py`), ROI/motion-energy buffering, and end-to-end demo integration |
| **Mohamed Tamer** | **Data Engineering & ML** | ArabSign & How2Sign `BiLSTM + CTC` pipeline (`ml/sign_language/`), CI/CD quality gates, repo architecture, and cross-track integration |
| **Radwa Sayed** | **Data Engineering & ML** | KArSL-502 data curation, verification delta & QC audits (`karsl/data/`), `SignCNN502` / `SignGRU502` baselines, and LOSO v2 experiments |
| **Logain Mohamed** | **Data Engineering & ML** | WLASL-2000 & WLASL-100 data pipeline, holistic shoulder normalization, Transformer/CNN/GRU training & inference API (`wlasl/ml/`) |
| **Nouran Ibrahim** | **Data Engineering & ML** | Isharah-500 signer-independent `BiGRU + CTC`, hand-centric feature normalization, SLI + Exact CTC + Temporal TTA experiments (`isharah500/`) |
| **Roaa Elaaser** | **Natural Language Processing (NLP)** | Bidirectional Sign-to-Text & Text-to-Sign engines, Arabic normalization, `SignGrammarOrderer`, grounding/safety validators, and FastAPI NLP routes (`backend/app/nlp/`) |

---

## 2. End-to-End System Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│                          SIGNOVA PIPELINE                               │
└─────────────────────────────────────────────────────────────────────────┘

[ 1. Input Layer ]
   ├── Camera / Video Clip ──► MediaPipe Landmarks (Hand / Holistic)
   └── Spoken / Written Text (Arabic ar-EG / ar-MSA, English en)

[ 2. ML Recognition Layer (Sign-to-Gloss) ]
   ├── Continuous ArSL / ASL: BiLSTM + CTC (ml/sign_language/)
   ├── Continuous SI ArSL:    BiGRU + CTC / SLI Holistic + TTA (isharah500/)
   ├── Isolated ArSL (502):   1D CNN / BiGRU / LOSO v2 (karsl/ml/)
   └── Isolated ASL (2000):   Transformer / 1D-CNN / BiGRU (wlasl/ml/)

[ 3. Backend CV Boundary (backend/app/cv_boundary/ & nlp/cv_adapter.py) ]
   ├── Validates CanonicalCVPredictionInput (confidence, calibration, status)
   ├── Rejects raw coordinate tensors (T,126), (T,2,63), (32,150)
   └── Isolates uncalibrated / KArSL research candidates (confirmed=False)

[ 4. Bidirectional NLP Engine (backend/app/nlp/) ]
   ├── Sign-to-Text: GlossProcessor -> EvidenceRegistry -> SemanticGrounding
   │                 -> Arabic/English Realization (ar-EG / ar-MSA / en)
   └── Text-to-Sign: TextNormalizer -> LanguageAnalyzer -> SignGrammarOrderer
                     (Time -> Topic -> Comment -> WH/Neg) -> AvatarPayload

[ 5. Assistive Output Contracts ]
   ├── REST API (FastAPI /api/v1/*)
   ├── TTSHandoffPayload (v1.0.0 — blocks speakable=True on unconfirmed outputs)
   └── AvatarPayload (v1.0.0 — blocks playable=True on missing sign assets)
```

---

## 3. Datasets & Linguistic Governance (ADR-001)

All datasets follow strict provenance, signer-independence, and linguistic separation rules documented in [`docs/decisions/ADR_001_p2_datasets_evaluation.md`](decisions/ADR_001_p2_datasets_evaluation.md).

| Dataset | Language | Task Type | Total Samples / Clips | Signers | Split Protocol |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **ArabSign** | `ArSL` | Continuous Sentences | **9,335** samples (50 sentences, 98 glosses) | 6 | Signer-Independent (Train: S01–04 [6,323], Val: S05 [1,500], Test: S06 [1,512]) |
| **Isharah-500** | `ArSL` | Continuous Sentences | **7,500** samples (490+ sentences) | 15 | Signer-Independent (SI) & Unseen-Sentence (US) splits |
| **How2Sign** | `ASL` | Continuous Multimodal | **35,263** sentences (56 hours) | 11 | Official Train (31,165) / Val (1,741) / Test (2,357) |
| **KArSL-502** | `ArSL` | Isolated Words (502 classes) | **75,515** source entries (~75,095 verified) | 3 | 3-Fold Signer-Independent / LOSO |
| **WLASL-2000** | `ASL` | Isolated Words (2,000 classes) | **10,035** preprocessed clips (1,999 active classes) | Multi-source | Official WLASL v0.3 Train (6,369) / Val (2,016) / Test (1,650) |

### Key Data Engineering Guarantees
- **Zero Video Bloat in Git:** Large raw `.mp4`, `.7z`, and `.npy` archives are excluded from Git via `.gitignore` and quality gates; remote/cloud manifests and Google Colab notebooks handle heavy media processing.
- **Zero Leakage Splits:** Signer-independent evaluation protocols are verified via automated tests (`tests/test_p2_datasets.py`, `karsl/tests/test_split_pipeline.py`).

---

## 4. Machine Learning & Deep Learning Tracks

### Track 1 & 3: Continuous Sign Recognition — ArabSign & How2Sign
- **Module:** [`ml/sign_language/`](../ml/sign_language/README.md)
- **Architecture (`ContinuousSignBiLSTM`):**
  - Input: Normalized 2-hand keypoints `(T, 126)` with temporal NaN interpolation and wrist-centered normalization.
  - Spatial Projection: `Linear(126 -> 256) + LayerNorm + ReLU + Dropout(0.2)`
  - Sequence Encoder: 2-layer Bidirectional LSTM (`256 x 2 = 512` hidden units)
  - Objective: `CTCLoss` (Connectionist Temporal Classification) with Greedy / Beam Search decoding.
- **Training Runs (NVIDIA RTX 5060 Laptop GPU, PyTorch `2.11.0+cu128`):**
  - **ArabSign (5 epochs, 6,323 train / 1,500 val):** Train CTC loss `5.2308 -> 3.8025`; best validation CTC loss `3.7816` at Epoch 4 (`15.07%` token accuracy).
  - **How2Sign Pilot (5 epochs, 2,000 train / 500 val, 5,856 tokens):** Train CTC loss `9.7094 -> 6.7265`; best validation CTC loss `7.3555` at Epoch 1.
- **Inference & NLP Bridge:** `predict()` and `predict_video()` return glosses, confidence, latency (`<15ms` on keypoint sequences), plus `GlossToTextTranslator` for exact/fuzzy ArSL gloss $\rightarrow$ Spoken Arabic & English mapping.

---

### Track 2: Signer-Independent Continuous ArSL — Isharah-500
- **Module:** [`isharah500/`](../isharah500/README.md)
- **Research Evolution & Verified Results** ([`FINAL_RESEARCH_RESULTS.md`](../isharah500/reports/FINAL_RESEARCH_RESULTS.md)):

| Model / Configuration | Samples | Exact Match | Gloss Error Rate (GER) |
| :--- | :---: | :---: | :---: |
| Original BiGRU-CTC | 2,000 | 4.10% | 77.14% |
| Double CoSign (Official Keypoints) | 2,000 | 69.65% | 18.09% |
| Double CoSign (Extracted Keypoints) | 21 | 33.33% | 39.78% |
| SLI Greedy (Dev) | 21 | 42.86% | 27.96% |
| SLI + Sentence Correction | 21 | 66.67% | 22.58% |
| SLI + Exact CTC | 21 | 76.19% | 22.58% |
| SLI + CTC + TTA (Dev subset) | 21 | 80.95% | 17.20% |
| SLI + CTC + TTA (Validation) | 50 | 70.00% | 25.00% |
| **SLI + CTC + TTA (Final Test)** | **40** | **67.50%** | **26.67%** |

- **Selected Pipeline:** `SLI Phone V1 + MediaPipe Holistic V2 + Exact CTC + Temporal TTA` (27/40 exact sentence matches on the 40-sample final test; 39/40 candidate coverage across 490 supported sentences; mean processing time `24.86 s/sample` as a research prototype).
- **Production Integration:** Includes `isharah500/sli_recognition/` (`signova_recognizer.py`, `ctc_decoder.py`, `holistic_extractor.py`).

---

### Track 4: Isolated Arabic Sign Recognition — KArSL-502
- **Module:** [`karsl/ml/`](../karsl/ml/README.md)
- **v1 Frozen Baseline (`SignCNN502` & `SignGRU502`):**
  - Input: `32` frames $\times$ `50` pose/hand landmarks $\times$ `(x, y, valid)` = `(32, 150)`.
  - `SignCNN502` (`576,886` parameters, temperature calibration `T = 2.414`):
    - Signer-2 Validation (25,254 PASS samples): **38.71% Top-1**, **63.24% Top-5**, `0.3518` Macro F1.
    - Signer-1 Restricted Test (500 classes, 24,536 samples): **52.52% Top-1**, **74.29% Top-5**, `0.4852` Macro F1.
    - Safety Policy: Because calibration threshold criteria were not satisfied for autonomous acceptance, `KArSL502Predictor` returns `status="uncertain"` (`confirmed=False`) and exposes `top_k` provisional candidates via `integration/research_preview.py`.
- **v2 LOSO Accuracy Improvement (`cnn_502_loso_v2`):**
  - Recomputed 3-fold Leave-One-Signer-Out (LOSO) results with hand-velocity augmentation ([`loso_results_consistent.json`](../karsl/ml/reports/loso_results_consistent.json)):
    - **Test Signer 1 (25,106 samples):** **76.89% Top-1**, **92.05% Top-5**, `0.7456` Macro F1.
    - **Test Signer 2 (25,254 samples):** **66.99% Top-1**, **85.45% Top-5**, `0.6427` Macro F1.
    - **Test Signer 3 (25,032 samples):** **75.83% Top-1**, **91.05% Top-5**, `0.7336` Macro F1.
    - **Unweighted 3-Fold Mean:** **73.24% Top-1**, **89.52% Top-5**, **0.7073 Macro F1**.

---

### Track 5 (ASL Reference): Isolated American Sign Language — WLASL-2000
- **Module:** [`wlasl/ml/`](../wlasl/ml/README.md)
- **Input Representation:** MediaPipe Holistic keypoints `(T, 258)` — `33` pose landmarks `(x,y,z,vis)` + `21` left hand + `21` right hand, trimmed and shoulder-normalized (`max_len=80`).
- **WLASL-2000 Validation Results (mean of 3 seeds, 2,016 clips):**
  - **Transformer (hidden=128, dropout=0.3, 536,912 params):** **25.96% Top-1**, **49.19% Top-5**
  - Transformer (dropout=0.2): 25.78% Top-1, 48.40% Top-5
  - Transformer (hidden=256, 1,596,112 params): 23.03% Top-1, 44.39% Top-5
  - 1D-CNN (746,064 params): 12.57% Top-1, 30.22% Top-5
- **WLASL-2000 Test Results (1,650 clips):**
  - Train-only Transformer (3-seed mean): **23.86% Top-1**, **47.45% Top-5**
  - **Final Transformer (train + val):** **29.0% Top-1**, **54.6% Top-5** (per-word average `27.3%`).
- **Inference API:** `predict_video()` and `predict_keypoints()` in `wlasl/ml/src/wlasl_inference.py`, returning standardized JSON (`status`, `language="ASL"`, `text`, `confidence`, `top_k`, `error_code`).

---

## 5. Backend Platform & Bidirectional NLP Subsystem

- **Module:** [`backend/`](../backend/README.md) & [`docs/nlp/`](nlp/NLP_SYSTEM_ARCHITECTURE.md)
- **Tech Stack:** Python 3.12, FastAPI, Pydantic v2, `pydantic-settings`, Uvicorn, `httpx` (strictly isolated from heavy ML dependencies like `torch` and `mediapipe`).

### API Endpoints
| Endpoint | Method | Purpose |
| :--- | :--- | :--- |
| `/api/v1/health` | `GET` | Liveness probe |
| `/api/v1/ready` | `GET` | Readiness probe (reports explicit `not_configured` downstream states) |
| `/api/v1/sessions` | `POST` / `GET` / `DELETE` | Communication session lifecycle & bounded context isolation |
| `/api/v1/sessions/{session_id}/context` | `DELETE` | Clear session context history |
| `/api/v1/translate/sign-to-text` | `POST` | Boundary route (blocks ArSL research sessions on production ESL route) |
| `/api/v1/nlp/sign-to-text` | `POST` | Full Sign-to-Text NLP pipeline (`ar-EG`, `ar-MSA`, `en`) |
| `/api/v1/nlp/text-to-sign` | `POST` | Full Text-to-Sign grammar ordering + `AvatarPayload` IR |
| `/api/v1/nlp/normalize` | `POST` | Conservative Arabic/English text normalization |
| `/api/v1/nlp/analyze` | `POST` | Sentence segmentation, negation, question, entity & dialect detection |
| `/api/v1/nlp/capabilities` | `GET` | Runtime NLP feature and provider capability matrix |

### Safety, Grounding & Handoff Contracts
- **No Raw Tensor Leakage:** `cv_adapter.py` and `cv_boundary/validator.py` reject raw keypoint tensors and enforce `CanonicalCVPredictionInput`.
- **Fail-Closed Grounding:** `SemanticGroundingVerifier` and `TranslationOutputValidator` ensure unverified or uncertain CV predictions never trigger fabricated translations (`UNSUPPORTED` / `PARTIAL` status).
- **Safe Avatar & TTS Contracts:** `AvatarPayload` (`v1.0.0`) and `TTSHandoffPayload` (`v1.0.0`) strictly set `playable=False` / `speakable=False` when verified assets or confirmed outputs are absent.
- **External LLM Disabled by Default:** `OpenAICompatibleNLPProvider` requires explicit opt-in (`NLP_EXTERNAL_PROVIDER_ENABLED=False` by default), with zero hardcoded API keys and prompt-injection defenses.

---

## 6. Web Application (`frontend/`) & Browser TTS Architecture

SIGNOVA includes a dark-theme web application located in [`frontend/`](../frontend/index.html) and mounted directly on the FastAPI server at `/app/` (with `/` redirecting to `/app/`).

- **Zero External TTS Dependency:** Speech synthesis is performed locally in the browser via the **Web Speech API (`window.speechSynthesis`)** supporting `ar-EG`, `ar-SA`, and `en-US`, gated by the backend `TTSHandoffPayload` contract.
- **4 Interactive Views:**
  1. **Sign-to-Text Studio (CV + ML):** Live webcam capture (`getUserMedia`) with signer ROI bounding-box overlay, video file upload (`.mp4`/`.webm`), 5 deterministic demo presets, gloss chips, Arabic/English display, and Auto-Speak TTS.
  2. **Text-to-Sign Studio (NLP):** Connects live to `POST /api/v1/nlp/normalize`, `POST /api/v1/nlp/analyze`, and `POST /api/v1/nlp/text-to-sign` to display normalized forms, dialect/question/negation detection, grammar-ordered glosses, and `AvatarPayload` IR.
  3. **Tracks & Benchmarks Dashboard:** Displays verified metrics for all 5 ML tracks.
  4. **API & Team Inspector:** Displays team ownership and live `GET /api/v1/nlp/capabilities` probe.

---

## 7. Computer Vision & Streaming Contracts

- **Real-Time Streaming (`ml/sign_language/src/cv_interface.py`):**
  - `StreamingKeypointBuffer`: Sliding temporal window (`window_size=60`, `stride=15`) with motion-energy thresholding to skip idle frames.
  - `RealtimeCVStreamProcessor`: Direct OpenCV camera frame ingestion $\rightarrow$ MediaPipe landmarks $\rightarrow$ ML inference.
  - `extract_keypoints_from_video()`: Batch extraction for `.mp4`, `.avi`, `.mov`.
- **KArSL Experimental Adapter:** `karsl/ml/integration/karsl_cv_adapter.py` (`extract_karsl_landmarks()`, validated against `mediapipe==0.10.21`).
- **Integration Guide:** [`docs/CV_INTEGRATION_GUIDE.md`](CV_INTEGRATION_GUIDE.md) and [`docs/nlp/NLP_CV_HANDOFF_CONTRACT.md`](nlp/NLP_CV_HANDOFF_CONTRACT.md).

---

## 8. Quality Assurance, CI/CD & Automated Testing Summary

Every push and pull request triggers [`.github/workflows/ci.yml`](../.github/workflows/ci.yml) with 5 automated gates:
1. **Lint & Formatting (`Ruff`):** Enforces PEP8, import sorting, and double-quote formatting across all Python files.
2. **Security Audit (`Bandit`):** Scans `scripts/` and `karsl/scripts/` (plus `backend/app/` verified at 0 issues).
3. **Domain Guardrails & Hygiene (`scripts/ci/check_project_quality.py`):** Secrets scan, git hygiene, notebook JSON integrity, **ADR-001 Linguistic Guardrails**, and core deliverable presence (5/5 PASS).
4. **Unified Pytest Suite (`pyproject.toml`):**

| Test Suite | Path | Scope |
| :--- | :--- | :--- |
| **Cross-Dataset & Splits** | `tests/test_p2_datasets.py` | How2Sign & ArabSign schemas, ADR-001 flags, 0% signer leakage |
| **KArSL Data & ML** | `karsl/tests/`, `karsl/ml/tests/` | QC, 3-fold splits, baselines, artifact SHA-256, CV adapter |
| **Isharah-500** | `isharah500/tests/` | CTC loss, hand-centric features, tracking, inference, error analysis |
| **ArabSign & How2Sign** | `ml/sign_language/tests/` | DataLoader, BiLSTM forward, CV/NLP bridges, video inference |
| **WLASL-2000** | `wlasl/ml/tests/` | Preprocessing parity, Transformer/CNN/GRU models, predictor API |
| **Backend & NLP** | `backend/tests/` | **74 tests** covering FastAPI, sessions, CV boundary, bidirectional NLP |

5. **CI Pipeline Gate:** Blocks merge if any of the above 4 jobs fail.

---

## 9. Recorded Demo Video Walkthrough Script

Recommended **3–4 minute** recorded demo sequence using the live web app (`uvicorn backend.app.main:app --host 127.0.0.1 --port 8000` $\rightarrow$ `http://127.0.0.1:8000/app/`):

1. **0:00 – 0:30 | Platform Boot & Health Check:** Show the dark-theme SIGNOVA web UI with `Backend Online (FastAPI)` green indicator, click **New Session** to create a live `/api/v1/sessions` session.
2. **0:30 – 1:15 | Live Camera / Video Upload + CV ROI:** Click **Start Camera** (or upload a sign clip) to demonstrate the live CV capture stage, FPS telemetry, and centered signer ROI overlay.
3. **1:15 – 2:00 | Continuous ArSL & Browser TTS:** Click **ArabSign: Greeting**, show recognized glosses (`السلام عليكم رحمة الله بركة`), spoken Arabic output, confidence/latency (`12.4 ms`), and click **Speak Arabic (Browser TTS)** to hear local Web Speech synthesis.
4. **2:00 – 2:30 | Safety Governance (KArSL Uncertain & WLASL ASL):** Click **KArSL-502 (Uncertain)** to demonstrate `confirmed: false` / `speakable: false` safety gating; then click **WLASL-2000 (ASL)** to show ASL `drink` recognition.
5. **2:30 – 3:30 | Bidirectional Text-to-Sign Studio:** Switch to **Text-to-Sign Studio**, run **Arabic Sample** (`السلام عليكم كيف حالك اليوم؟`) and **English Sample**, highlighting real-time `/api/v1/nlp/normalize`, `/analyze`, and `AvatarPayload` (`playable: false` contract honesty).
6. **3:30 – 4:00 | Benchmarks & Engineering Rigor:** Briefly show **Tracks & Benchmarks** and **API & Team** (`/api/v1/nlp/capabilities`).

---

## 10. Repository Map & Quickstart

```
SIGNOVA/
├── backend/                  # FastAPI platform & bidirectional NLP engine
├── data/                     # Canonical metadata & splits (ArabSign, How2Sign)
├── docs/                     # Guides, dataset cards, ADRs, NLP specs, full docs & slides
├── frontend/                 # Dark-theme web app + Browser Web Speech TTS
├── isharah500/               # Track 2: Isharah-500 continuous SI ArSL + SLI
├── karsl/                    # Track 4: KArSL-502 isolated ArSL (CNN, GRU, LOSO v2)
├── ml/sign_language/         # Track 1 & 3: ArabSign & How2Sign BiLSTM+CTC + CV/NLP
├── notebooks/                # Colab/cloud training notebooks
├── scripts/                  # CI quality gate & metadata tools
├── tests/                    # Cross-dataset integrity tests
├── wlasl/                    # Track 5: WLASL-2000 isolated ASL (Transformer/CNN/GRU)
├── pyproject.toml            # Unified Ruff, Bandit, and Pytest configuration
└── .github/workflows/        # Automated CI/CD pipelines
```

### Quickstart Commands

```bash
# 1. Install core + dev + backend dependencies
pip install -r requirements.txt -r requirements-dev.txt
pip install -r backend/requirements.txt httpx
pip install torch --index-url https://download.pytorch.org/whl/cpu

# 2. Run Project Quality Gate (5/5 checks)
python scripts/ci/check_project_quality.py

# 3. Run Backend & NLP Test Suite (74 tests)
python -m pytest backend/tests

# 4. Run Full Unified Test Suite
python -m pytest

# 5. Start the Full-Stack SIGNOVA Web App & API Server
uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
# Open http://127.0.0.1:8000/app/ in Chrome or Edge
```

---

## 11. Current Limitations, Blockers & Roadmap

As documented in [`NLP_FINAL_IMPLEMENTATION_REPORT.md`](nlp/NLP_FINAL_IMPLEMENTATION_REPORT.md) and each track's model card:
1. **Production ESL Dataset (`BLK-01`):** No verified production Egyptian Sign Language (`ESL`) corpus/lexicon is yet available; `ArSL` tracks remain isolated for research only per ADR-001.
2. **3D Avatar Animation Assets (`BLK-02`):** `AvatarPayload` emits validated engine-agnostic sequences, but downstream 3D sign animation assets and renderer remain external.
3. **NLI Grounding Verifier & External LLM (`BLK-03`, `BLK-04`):** Optional external LLM provider and independent NLI verifier are disabled by default for safety until configured in deployment.
4. **Browser TTS vs. Neural Arabic TTS:** Current web app uses built-in Browser Web Speech API (zero external dependencies); future production deployment can optionally plug in an external neural `ar-EG` TTS engine via `TTSHandoffPayload`.
5. **Cross-Track Real-Time Optimization:** Isharah SLI prototype (`24.86 s/sample`) requires inference optimization (e.g., ONNX/TensorRT or lightweight streaming window) before real-time deployment.
