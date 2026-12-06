"""Generate SIGNOVA's 60-minute dark-theme technical presentation (.pptx + interactive .html)."""

from __future__ import annotations

import html
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
LOGO_PATH = ROOT / "docs" / "assets" / "signova_logo.jpg"

SLIDES = [
    {
        "section": "Cover",
        "time": "00:00",
        "title": "SIGNOVA",
        "subtitle": "Multimodal Bidirectional Sign Language & Assistive Communication Platform",
        "bullets": [
            "60-Minute Technical Jury Defense (6 Members × 10 Minutes)",
            "Mohammed Wael (Team Lead & CV) · Mohamed Tamer · Radwa Sayed · Logain Mohamed · Nouran Ibrahim (Data/ML) · Roaa Elaaser (NLP)",
            "Primary Mission: Egyptian Sign Language (ESL) ↔ ar-EG  |  Secondary: ASL ↔ en  |  Research: ArSL (ADR-001)",
        ],
        "notes": "Welcome the technical jury. Introduce SIGNOVA's mission and outline the 60-minute structure (10 minutes per team member).",
        "is_cover": True,
    },
    # --- Part 1: Mohammed Wael (00:00 - 10:00) ---
    {
        "section": "Part 1 · Mohammed Wael (Team Lead & CV)",
        "time": "00:00 – 02:30",
        "title": "Problem Statement & Egypt-First Mission",
        "subtitle": "Closing the visual-spoken communication gap with linguistic rigor",
        "bullets": [
            "Deaf & Hard-of-Hearing (DHH) citizens face daily barriers in healthcare, education, banking, and public services.",
            "Sign languages are independent visual-spatial grammars — not word-for-word encodings of spoken Arabic or English.",
            "Most existing tools target ASL only and ignore Arabic Sign Language (ArSL) and Egyptian Sign Language (ESL).",
            "SIGNOVA enforces an Egypt-First mission while strictly isolating ArSL research datasets from ESL production routes (ADR-001).",
        ],
        "notes": "Mohammed Wael (00:00-02:30): Frame the real-world problem, why ESL/ArSL differs from spoken Arabic, and why ADR-001 prevents silent linguistic corruption.",
    },
    {
        "section": "Part 1 · Mohammed Wael (Team Lead & CV)",
        "time": "02:30 – 05:00",
        "title": "End-to-End System Architecture",
        "subtitle": "Decoupled 5-layer pipeline from camera frames to speech & avatar IR",
        "bullets": [
            "1. Input Layer: Live webcam / video clip OR Arabic/English spoken & written text.",
            "2. CV & Landmark Layer: MediaPipe Hand & Holistic landmark extraction (126-D, 150-D, or 258-D normalized keypoints).",
            "3. ML Recognition Layer: 5 specialized tracks (BiLSTM+CTC, BiGRU+CTC, SLI+TTA, 1D-CNN LOSO v2, Transformer).",
            "4. Backend CV Boundary & Bidirectional NLP: FastAPI (/api/v1/*) rejects raw tensors and enforces fail-closed semantic grounding.",
            "5. Assistive Output: Web UI (/app/) with Browser Web Speech API TTS (zero external TTS) & AvatarPayload IR.",
        ],
        "notes": "Walk through the 5 architectural layers and highlight strict separation between heavy ML/CV and lightweight FastAPI backend.",
    },
    {
        "section": "Part 1 · Mohammed Wael (Team Lead & CV)",
        "time": "05:00 – 07:30",
        "title": "Computer Vision & Streaming Pipeline",
        "subtitle": "Real-time sliding windows, motion-energy gating & ROI normalization",
        "bullets": [
            "StreamingKeypointBuffer (ml/sign_language/src/cv_interface.py): window_size=60, stride=15, motion-energy thresholding skips idle frames.",
            "RealtimeCVStreamProcessor: Ingests OpenCV frames -> MediaPipe landmarks -> triggers ML inference with <15 ms sequence latency.",
            "KArSL CV Adapter (karsl/ml/integration/karsl_cv_adapter.py): Extracts 32×150 pose+hand features validated on mediapipe==0.10.21.",
            "WLASL Holistic Crop: Centered signer ROI (width = 0.9 × height) + shoulder-distance normalization.",
        ],
        "notes": "Explain how CV avoids redundant inference on static hands via motion energy and enforces consistent landmark layouts per model.",
    },
    {
        "section": "Part 1 · Mohammed Wael (Team Lead & CV)",
        "time": "07:30 – 10:00",
        "title": "Full-Stack Web App & Recorded Demo Flow",
        "subtitle": "FastAPI-served dark UI (/app/) with Browser Web Speech TTS",
        "bullets": [
            "Mounted directly in backend/app/main.py at /app/ — zero external frontend build server required.",
            "Sign-to-Text Studio: Webcam capture, video upload, ROI HUD, deterministic demo presets, and Browser Web Speech API (ar-EG / en-US).",
            "Text-to-Sign Studio: Live calls to /api/v1/nlp/normalize, /analyze, and /text-to-sign with AvatarPayload inspection.",
            "Recorded Demo Script (3-4 min): Session creation -> Camera/ROI -> ArabSign ArSL + Browser TTS -> KArSL uncertain gate -> Text-to-Sign.",
        ],
        "notes": "Present the recorded demo walkthrough and hand off to Mohamed Tamer at 10:00.",
    },
    # --- Part 2: Mohamed Tamer (10:00 - 20:00) ---
    {
        "section": "Part 2 · Mohamed Tamer (Data & ML)",
        "time": "10:00 – 12:30",
        "title": "ADR-001 Governance & Zero-Leakage Data",
        "subtitle": "Linguistic separation and cloud-first metadata manifests",
        "bullets": [
            "ADR-001 Rule: ArabSign, Isharah-500, and KArSL-502 are tagged sign_language='ArSL' with DIALECT_NOT_ESL — never relabeled as ESL.",
            "Separate vocabularies, tokenizers, CTC blank indices, and checkpoints per dataset.",
            "Zero Video Bloat in Git: Large raw .mp4/.7z/.npy files stay external; Git tracks canonical CSV manifests and checksums.",
            "ArabSign Signer-Independent Split: Train S01–04 (6,323), Val S05 (1,500), Test S06 (1,512) — 0.00% signer leakage.",
        ],
        "notes": "Mohamed Tamer (10:00-12:30): Explain ADR-001 and how signer-independent splits prevent overfitting to signer appearance.",
    },
    {
        "section": "Part 2 · Mohamed Tamer (Data & ML)",
        "time": "12:30 – 15:00",
        "title": "Continuous Sign Recognition: BiLSTM + CTC",
        "subtitle": "Sequence modeling without frame-level gloss alignment (ml/sign_language/)",
        "bullets": [
            "Input Preprocessing: Temporal NaN interpolation -> wrist-centered spatial normalization -> (T, 126) 2-hand tensor.",
            "Architecture (ContinuousSignBiLSTM): Linear(126->256) + LayerNorm + ReLU + Dropout(0.2) -> 2-layer BiLSTM (512-D) -> Linear head.",
            "Why CTCLoss? Continuous sign videos lack frame-by-frame gloss timestamps; CTC marginalizes over all valid monotonic alignments.",
            "Dynamic Batching: Packed sequence collation eliminates wasted compute on padding frames.",
        ],
        "notes": "Explain the ContinuousSignBiLSTM layers and why CTC is required for continuous unaligned gloss sequences.",
    },
    {
        "section": "Part 2 · Mohamed Tamer (Data & ML)",
        "time": "15:00 – 17:30",
        "title": "ArabSign & How2Sign Training Results",
        "subtitle": "Empirical runs on RTX 5060 (PyTorch 2.11+cu128) & inference API",
        "bullets": [
            "ArabSign (9,335 samples, 98 glosses): 5 epochs -> Train CTC loss 5.2308 -> 3.8025; Best Val CTC loss 3.7816 (Epoch 4, 15.07% token acc).",
            "How2Sign Pilot (35,263 total sentences; 2,000 train / 500 val pilot, 5,856 ASL tokens): Train CTC loss 9.7094 -> 6.7265; Best Val 7.3555.",
            "Production Inference API: predict() and predict_video() return structured JSON with glosses, confidence, and <15 ms keypoint latency.",
            "NLP Gloss Bridge: GlossToTextTranslator maps ArSL glosses to Modern Standard Arabic & English with fuzzy Levenshtein matching.",
        ],
        "notes": "Report exact training/validation losses from evaluation_report.md honestly and explain the <15 ms inference API.",
    },
    {
        "section": "Part 2 · Mohamed Tamer (Data & ML)",
        "time": "17:30 – 20:00",
        "title": "CI/CD, Quality Gates & Unified Test Suite",
        "subtitle": "5 automated GitHub Actions gates protecting main on every push",
        "bullets": [
            "Ruff Lint & Format: Enforces PEP8, import sorting, and formatting across 166+ Python files.",
            "Bandit Security Audit: Automated static vulnerability scanning across scripts and backend.",
            "Custom Quality Gate (check_project_quality.py): 5/5 checks — Secrets, Git Hygiene, Notebook JSON, ADR-001, Deliverables.",
            "Unified Pytest (pyproject.toml): Single command executes all 6 test suites (Data, KArSL, Isharah, ArabSign/How2Sign, WLASL, Backend).",
        ],
        "notes": "Highlight engineering discipline: CI/CD catches dependency, formatting, and ADR-001 regressions before merge. Hand off to Radwa Sayed.",
    },
    # --- Part 3: Radwa Sayed (20:00 - 30:00) ---
    {
        "section": "Part 3 · Radwa Sayed (Data & ML · KArSL-502)",
        "time": "20:00 – 22:30",
        "title": "KArSL-502 Data Curation & Verification Audits",
        "subtitle": "75,515 source entries across 502 isolated Arabic sign classes",
        "bullets": [
            "Scale: 75,515 source entries across 3 signers and 502 isolated Arabic sign classes (3-fold signer-disjoint protocol).",
            "QC & Verification Delta Audits (karsl/data/reports/): Automated checks for duplicate sample IDs, frame alignment, and pose visibility.",
            "Strict Leakage Guard: Classes 27 & 28 raw duplicates and prior exposed paths documented and excluded from frozen v1 test protocol.",
            "Portable Keypoint Pipeline: SHA-256 verified preprocessing (pose_v1_32x50_xy_visibility_shoulder_conf05) -> (32, 150) features.",
        ],
        "notes": "Radwa Sayed (20:00-22:30): Detail KArSL-502 scale, QC registers, and verification delta audits.",
    },
    {
        "section": "Part 3 · Radwa Sayed (Data & ML · KArSL-502)",
        "time": "22:30 – 25:00",
        "title": "Frozen v1 Baselines: SignCNN502 & SignGRU502",
        "subtitle": "Reproducible checkpoints with temperature calibration",
        "bullets": [
            "SignCNN502 (576,886 params): Temporal 1D-CNN over (32, 150) pose+hand landmarks; selected at Epoch 12.",
            "Signer-2 Validation (25,254 PASS samples): 38.71% Top-1, 63.24% Top-5, 0.3518 Macro F1.",
            "Signer-1 Restricted Test (500 classes, 24,536 samples): 52.52% Top-1, 74.29% Top-5, 0.4852 Macro F1.",
            "Temperature Calibration (T = 2.414): Validation ECE reduced from 0.3474 to 0.0461; Test ECE reduced from 0.2656 to 0.1118.",
        ],
        "notes": "Present v1 CNN/GRU metrics and explain how temperature scaling calibrated confidence scores without altering Top-1 accuracy.",
    },
    {
        "section": "Part 3 · Radwa Sayed (Data & ML · KArSL-502)",
        "time": "25:00 – 27:30",
        "title": "Safety Policy & Provisional Research Contract",
        "subtitle": "Honest uncertainty handling for Backend/NLP integration",
        "bullets": [
            "Because no acceptance threshold satisfied the v1 calibration criterion, deployed v1 policy returns status='uncertain' (0% autonomous coverage).",
            "KArSL502Predictor & research_preview.py expose top-k classes as provisional research_candidate with confirmed=false.",
            "Backend cv_adapter.py enforces esl_eligible=false and blocks unconfirmed KArSL outputs from triggering TTS.",
            "Cross-platform SHA-256 verification guarantees exact frozen source & checkpoint reproducibility.",
        ],
        "notes": "Emphasize scientific honesty: rather than overclaiming accuracy, v1 refuses unsafe autonomous predictions.",
    },
    {
        "section": "Part 3 · Radwa Sayed (Data & ML · KArSL-502)",
        "time": "27:30 – 30:00",
        "title": "KArSL-502 v2 LOSO Accuracy Improvement",
        "subtitle": "Hand-velocity feature expansion boosts mean Top-1 to 73.24%",
        "bullets": [
            "v2 Upgrade (cnn_502_loso_features_v2): Added hand-velocity dynamics & 3-fold Leave-One-Signer-Out (LOSO) evaluation.",
            "Fold 1 (Test Signer 1, 25,106 samples): 76.89% Top-1  |  92.05% Top-5  |  0.7456 Macro F1.",
            "Fold 2 (Test Signer 2, 25,254 samples): 66.99% Top-1  |  85.45% Top-5  |  0.6427 Macro F1.",
            "Fold 3 (Test Signer 3, 25,032 samples): 75.83% Top-1  |  91.05% Top-5  |  0.7336 Macro F1.",
            "Unweighted 3-Fold Mean: 73.24% Top-1  |  89.52% Top-5  |  0.7073 Macro F1.",
        ],
        "notes": "Highlight the massive +34.5% validation Top-1 jump in v2 LOSO and hand off to Logain Mohamed.",
    },
    # --- Part 4: Logain Mohamed (30:00 - 40:00) ---
    {
        "section": "Part 4 · Logain Mohamed (Data & ML · WLASL)",
        "time": "30:00 – 32:30",
        "title": "WLASL-2000 Pipeline & Holistic Preprocessing",
        "subtitle": "Isolated ASL benchmark across 1,999 active word classes",
        "bullets": [
            "Data Acquisition: 13,785 metadata rows -> 10,161 downloaded clips (26% dead source links filtered) -> 10,035 usable clips.",
            "Split Distribution: Train 6,369  |  Validation 2,016  |  Test 1,650 (avg ~3.3 training clips/word).",
            "Holistic Keypoints (T, 258): 33 pose (x,y,z,vis) = 132 + left hand (63) + right hand (63); 126-D hand-only is insufficient.",
            "Normalization: Rest-frame trimming, shoulder-width scaling, missing-hand zeroing & resampling to max_len=80.",
        ],
        "notes": "Logain Mohamed (30:00-32:30): Explain WLASL data filtering and why body landmarks (shoulders/elbows/nose) are essential for normalization.",
    },
    {
        "section": "Part 4 · Logain Mohamed (Data & ML · WLASL)",
        "time": "32:30 – 35:00",
        "title": "Architecture Comparison: Transformer vs. CNN vs. GRU",
        "subtitle": "Multi-seed ablation across WLASL-100 and WLASL-2000",
        "bullets": [
            "WLASL-100 (3-seed mean, 997 clips): Transformer 64.3%/83.7% Val & 55.6%/78.1% Test vs. 1D-CNN (44.8% Test) & BiGRU (28.8% Test).",
            "WLASL-100 Final Transformer (Train+Val): 66.9% Top-1  |  80.6% Top-5.",
            "WLASL-2000 Val (3-seed mean, 2,016 clips): Transformer (h=128, drop=0.3, 536K params) 25.96% Top-1 / 49.19% Top-5.",
            "WLASL-2000 1D-CNN (746K params): 12.57% Top-1 / 30.22% Top-5; Larger Transformer (h=256, 1.6M params): 23.03% Top-1.",
        ],
        "notes": "Show why the compact 536K-param Transformer beat both 1D-CNN, BiGRU, and the larger over-parameterized h=256 Transformer.",
    },
    {
        "section": "Part 4 · Logain Mohamed (Data & ML · WLASL)",
        "time": "35:00 – 37:30",
        "title": "WLASL-2000 Final Test & Source-Domain Analysis",
        "subtitle": "Evaluating generalization across heterogeneous video sources",
        "bullets": [
            "Train-only Transformer (3-seed mean, 1,650 test clips): 23.86% Top-1  |  47.45% Top-5 (chance = 0.05%).",
            "Final Transformer (Train+Val): 29.0% Top-1  |  54.6% Top-5 (per-word macro average: 27.3%).",
            "Source Domain Shift Discovery (final_eval_test.json): asl5200 = 15.2% (520 clips) vs. all other sources = 35.4% (aslu 47.7%).",
            "Diagnostic Insight: asl5200 was 9.7% of train vs. 31.9% of test — adding Val clips boosted test Top-1 by +5.1%.",
        ],
        "notes": "Highlight the source-breakdown error analysis — a textbook example of domain shift diagnosis.",
    },
    {
        "section": "Part 4 · Logain Mohamed (Data & ML · WLASL)",
        "time": "37:30 – 40:00",
        "title": "WLASL Inference API, Parity & Limitations",
        "subtitle": "36 automated unit tests enforcing training/serving parity",
        "bullets": [
            "API: predict_video(path, top_k=5) and predict_keypoints(arr) in wlasl/ml/src/wlasl_inference.py.",
            "Checkpoint Guard: Validates preprocess_config (pose_keep, n_features=258, version) on load to prevent silent skew.",
            "Graceful Error Contract: Returns structured JSON error_code (no_hand, too_short, no_pose, unreadable_video) instead of crashing.",
            "Limitations: Few clips/word (~3.3), closed vocabulary, dictionary-style framing; 36 passed / 2 data-dependent skipped in pytest.",
        ],
        "notes": "Explain training-serving parity tests and hand off to Nouran Ibrahim.",
    },
    # --- Part 5: Nouran Ibrahim (40:00 - 50:00) ---
    {
        "section": "Part 5 · Nouran Ibrahim (Data & ML · Isharah-500)",
        "time": "40:00 – 42:30",
        "title": "Isharah-500: Signer-Independent Continuous ArSL",
        "subtitle": "7,500 samples across 15 signers & 490+ continuous sentences",
        "bullets": [
            "Two Strict Evaluation Protocols: Signer-Independent (SI — unseen signers) and Unseen-Sentence (US).",
            "Hand-Tracked Keypoints (T, 2, 63) + Quality Audits: Automated detection, corrupted-file recovery, and review registers.",
            "Strict Test Isolation: Pre-flight checks verify train/dev pipelines never touch SI test metadata during tuning.",
            "Blank Calibration & Error Analysis: Dedicated edit-operation alignment & blank-logit offset calibration tools.",
        ],
        "notes": "Nouran Ibrahim (40:00-42:30): Introduce Isharah-500's signer-independent challenge and strict test isolation.",
    },
    {
        "section": "Part 5 · Nouran Ibrahim (Data & ML · Isharah-500)",
        "time": "42:30 – 45:00",
        "title": "Hand-Centric Features & BiGRU-CTC Baseline",
        "subtitle": "Establishing the baseline and diagnosing failure modes",
        "bullets": [
            "Hand-Centric Normalization (isharah_features.py): Pre-normalization wrist anchoring, zeroing missing hands while keeping finite outputs.",
            "Target-Length Weighted CTC & Global Position Experiments: Evaluated in 5ep, 10ep, 15ep, and 30ep runs.",
            "Original BiGRU-CTC (2,000 samples): 4.10% Exact Match  |  77.14% Gloss Error Rate (GER).",
            "Key Finding: Hand-only BiGRU-CTC struggled on unseen signers with fast co-articulation, motivating Double CoSign & SLI.",
        ],
        "notes": "Explain why the initial BiGRU-CTC baseline had 77.14% GER and how error analysis guided the next iteration.",
    },
    {
        "section": "Part 5 · Nouran Ibrahim (Data & ML · Isharah-500)",
        "time": "45:00 – 47:30",
        "title": "SLI Phone V1 + Exact CTC + Temporal TTA",
        "subtitle": "Iterative progression from 4.10% to 67.50% Exact Match",
        "bullets": [
            "Double CoSign (Official Keypoints, 2,000 samples): 69.65% Exact Match  |  18.09% GER.",
            "SLI Greedy (Dev, 21 samples): 42.86% Exact  |  27.96% GER -> + Sentence Correction: 66.67% Exact  |  22.58% GER.",
            "SLI + Exact CTC (21 samples): 76.19% Exact  |  22.58% GER -> + Temporal TTA: 80.95% Exact  |  17.20% GER.",
            "SLI + CTC + TTA Validation (50 samples): 70.00% Exact Match  |  25.00% GER.",
        ],
        "notes": "Walk through the clear quantitative progression across decoding strategies (Greedy -> Sentence Correction -> Exact CTC -> TTA).",
    },
    {
        "section": "Part 5 · Nouran Ibrahim (Data & ML · Isharah-500)",
        "time": "47:30 – 50:00",
        "title": "Final Test Results & Production Handoff",
        "subtitle": "isharah500/sli_recognition/ package & optimization roadmap",
        "bullets": [
            "Final Test Evaluation (40 samples): 27/40 correct -> 67.50% Exact Match  |  26.67% GER  |  39/40 candidate coverage.",
            "Final Selection: SLI Phone V1 + MediaPipe Holistic V2 + Exact CTC + Temporal TTA across 490 supported sentences.",
            "Deliverable Package (isharah500/sli_recognition/): signova_recognizer.py, ctc_decoder.py, feats.py, holistic_extractor.py.",
            "Limitations & Roadmap: Known-sentence constraint & 24.86 s/sample prototype latency -> next step: ONNX/TensorRT streaming.",
        ],
        "notes": "Present the final 67.50% Exact Match result honestly with its prototype latency limitation. Hand off to Roaa Elaaser.",
    },
    # --- Part 6: Roaa Elaaser (50:00 - 60:00) ---
    {
        "section": "Part 6 · Roaa Elaaser (NLP & Backend)",
        "time": "50:00 – 52:30",
        "title": "FastAPI Backend & Bidirectional NLP Core",
        "subtitle": "Production-isolated service layer (backend/app/)",
        "bullets": [
            "Isolated Dependencies: FastAPI + Pydantic v2 + Uvicorn — zero heavy torch/mediapipe/opencv dependencies in backend.",
            "Versioned API (/api/v1/): /health, /ready, /sessions (TTL + bounded context), /translate/sign-to-text, and 5 /nlp/* endpoints.",
            "CV Boundary Service (cv_boundary/ & cv_adapter.py): Rejects raw tensors; enforces CanonicalCVPredictionInput & confidence bounds.",
            "TrackManager Isolation: Blocks ArSL research sessions from production ESL routes unless explicitly flagged.",
        ],
        "notes": "Roaa Elaaser (50:00-52:30): Explain why isolating the FastAPI backend from ML dependencies enables clean deployment and strict security.",
    },
    {
        "section": "Part 6 · Roaa Elaaser (NLP & Backend)",
        "time": "52:30 – 55:00",
        "title": "Sign-to-Text Grounding & Arabic NLP",
        "subtitle": "Zero-hallucination translation & conservative Arabic normalization",
        "bullets": [
            "TextNormalizer: Preserves Arabic orthography (أ/إ/آ/ا, ى/ي, ة/ه), mixed scripts, numbers, and dates across 3 idempotent forms.",
            "ArabicEnglishLanguageAnalyzer: Sentence segmentation, negation, question, entity & dialect detection with honest fallback.",
            "GlossProcessor & EvidenceRegistry: Preserves repetitions/timing/NMS; defaults to 0 fabricated ESL entries (PARTIAL / UNSUPPORTED).",
            "Optional LLM Provider: Disabled by default (NLP_EXTERNAL_PROVIDER_ENABLED=False), strict JSON parsing & prompt-injection defense.",
        ],
        "notes": "Explain fail-closed semantic grounding and why Arabic normalization must not destroy letter distinctions.",
    },
    {
        "section": "Part 6 · Roaa Elaaser (NLP & Backend)",
        "time": "55:00 – 57:30",
        "title": "Text-to-Sign Grammar & Safety Contracts",
        "subtitle": "SignGrammarOrderer, AvatarPayload IR & TTSHandoffPayload",
        "bullets": [
            "SignGrammarOrderer (text_to_sign.py): Reorders spoken Arabic/English into Time -> Topic -> Comment -> WH/Neg sign order.",
            "AvatarPayload (v1.0.0): Engine-agnostic sign sequence IR; strictly sets playable=False when verified 3D assets are missing.",
            "TTSHandoffPayload (v1.0.0): Consumed by the website's Browser Web Speech API; never sets speakable=True on unconfirmed outputs.",
            "Evaluation Framework (evaluation.py): Built-in WER, chrF, BLEU, abstention precision/recall, and dual-approver policy gates.",
        ],
        "notes": "Highlight bidirectional capability (Text-to-Sign grammar reordering) and strict Avatar/TTS safety contracts.",
    },
    {
        "section": "Part 6 · Roaa Elaaser (NLP & Backend)",
        "time": "57:30 – 60:00",
        "title": "Verification, Blockers & Live Q&A",
        "subtitle": "74 Backend/NLP tests (0.60s) · 0 Bandit issues · Ready for Jury Q&A",
        "bullets": [
            "Verification: 74/74 Backend & NLP tests pass in 0.60s; 0 Ruff errors; 0 Bandit security issues across backend/app/.",
            "Honest Production Blockers: BLK-01 (Verified ESL lexicon), BLK-02 (3D Avatar asset library), BLK-03 (External NLI verifier).",
            "Complete Repo Deliverables: Full Web App (/app/), Complete Technical Docs (docs/SIGNOVA_FULL_DOCUMENTATION.md), 5 ML tracks.",
            "Thank you! Open for Technical Jury Questions.",
        ],
        "notes": "Summarize verification results, state production blockers transparently, and open the floor for jury questions.",
    },
]


def build_pptx() -> Path:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    bg_dark = RGBColor(7, 11, 20)
    card_bg = RGBColor(17, 25, 45)
    cyan = RGBColor(6, 182, 212)
    indigo = RGBColor(99, 102, 241)
    white = RGBColor(248, 250, 252)
    muted = RGBColor(148, 163, 184)
    border = RGBColor(51, 65, 85)

    for idx, s in enumerate(SLIDES, 1):
        slide = prs.slides.add_slide(blank)

        # Background
        bg = slide.background.fill
        bg.solid()
        bg.fore_color.rgb = bg_dark

        # Top accent bar
        bar = slide.shapes.add_shape(
            MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.08)
        )
        bar.fill.solid()
        bar.fill.fore_color.rgb = cyan if idx % 2 == 1 else indigo
        bar.line.fill.background()

        if s.get("is_cover"):
            if LOGO_PATH.is_file():
                slide.shapes.add_picture(
                    str(LOGO_PATH), Inches(5.45), Inches(0.65), width=Inches(2.4)
                )

            title_box = slide.shapes.add_textbox(
                Inches(0.8), Inches(3.25), Inches(11.73), Inches(0.9)
            )
            tf = title_box.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.CENTER
            p.text = s["title"]
            p.font.size = Pt(46)
            p.font.bold = True
            p.font.color.rgb = cyan

            sub_box = slide.shapes.add_textbox(Inches(1.0), Inches(4.1), Inches(11.33), Inches(0.6))
            stf = sub_box.text_frame
            stf.word_wrap = True
            sp = stf.paragraphs[0]
            sp.alignment = PP_ALIGN.CENTER
            sp.text = s["subtitle"]
            sp.font.size = Pt(20)
            sp.font.color.rgb = white

            card = slide.shapes.add_shape(
                MSO_SHAPE.ROUNDED_RECTANGLE, Inches(1.0), Inches(5.0), Inches(11.33), Inches(1.85)
            )
            card.fill.solid()
            card.fill.fore_color.rgb = card_bg
            card.line.color.rgb = border
            ctf = card.text_frame
            ctf.word_wrap = True
            ctf.margin_left = Inches(0.3)
            ctf.margin_right = Inches(0.3)
            ctf.margin_top = Inches(0.2)
            for b_idx, bullet in enumerate(s["bullets"]):
                bp = ctf.paragraphs[0] if b_idx == 0 else ctf.add_paragraph()
                bp.alignment = PP_ALIGN.CENTER
                bp.text = bullet
                bp.font.size = Pt(14 if b_idx > 0 else 16)
                bp.font.bold = b_idx == 0
                bp.font.color.rgb = cyan if b_idx == 0 else muted
                bp.space_after = Pt(8)
        else:
            # Header logo
            if LOGO_PATH.is_file():
                slide.shapes.add_picture(
                    str(LOGO_PATH), Inches(12.25), Inches(0.22), width=Inches(0.75)
                )

            # Section + Time pill
            meta_box = slide.shapes.add_textbox(
                Inches(0.7), Inches(0.28), Inches(10.5), Inches(0.35)
            )
            mtf = meta_box.text_frame
            mp = mtf.paragraphs[0]
            mp.text = f"{s['section']}   |   {s['time']}"
            mp.font.size = Pt(12)
            mp.font.bold = True
            mp.font.color.rgb = cyan

            # Title
            title_box = slide.shapes.add_textbox(
                Inches(0.7), Inches(0.68), Inches(11.2), Inches(0.65)
            )
            tf = title_box.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.text = s["title"]
            p.font.size = Pt(30)
            p.font.bold = True
            p.font.color.rgb = white

            # Subtitle
            sub_box = slide.shapes.add_textbox(
                Inches(0.7), Inches(1.32), Inches(11.2), Inches(0.45)
            )
            stf = sub_box.text_frame
            stf.word_wrap = True
            sp = stf.paragraphs[0]
            sp.text = s["subtitle"]
            sp.font.size = Pt(16)
            sp.font.color.rgb = muted

            # Content Card
            card = slide.shapes.add_shape(
                MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.7), Inches(1.95), Inches(11.93), Inches(4.85)
            )
            card.fill.solid()
            card.fill.fore_color.rgb = card_bg
            card.line.color.rgb = border
            ctf = card.text_frame
            ctf.word_wrap = True
            ctf.margin_left = Inches(0.45)
            ctf.margin_right = Inches(0.45)
            ctf.margin_top = Inches(0.35)
            for b_idx, bullet in enumerate(s["bullets"]):
                bp = ctf.paragraphs[0] if b_idx == 0 else ctf.add_paragraph()
                bp.text = f"▸  {bullet}"
                bp.font.size = Pt(17)
                bp.font.color.rgb = white
                bp.space_after = Pt(18)

            # Footer
            foot_box = slide.shapes.add_textbox(
                Inches(0.7), Inches(7.0), Inches(11.93), Inches(0.35)
            )
            ftf = foot_box.text_frame
            fp = ftf.paragraphs[0]
            fp.text = f"SIGNOVA Technical Jury Defense   ·   Slide {idx} / {len(SLIDES)}"
            fp.font.size = Pt(11)
            fp.font.color.rgb = muted

        # Speaker Notes
        notes_slide = slide.notes_slide
        notes_slide.notes_text_frame.text = s["notes"]

    out_path = OUT_DIR / "SIGNOVA_Technical_Presentation.pptx"
    prs.save(str(out_path))
    return out_path


def build_html() -> Path:
    slides_html = []
    for idx, s in enumerate(SLIDES, 1):
        bullets_li = "".join(f"<li>{html.escape(b)}</li>" for b in s["bullets"])
        cover_img = (
            '<img src="../assets/signova_logo.jpg" alt="SIGNOVA Logo" class="cover-logo" />'
            if s.get("is_cover")
            else '<img src="../assets/signova_logo.jpg" alt="SIGNOVA" class="corner-logo" />'
        )
        slides_html.append(
            f"""
            <section class="slide {"cover-slide" if s.get("is_cover") else ""}" data-index="{idx}">
              {cover_img}
              <div class="slide-meta">
                <span class="pill-section">{html.escape(s["section"])}</span>
                <span class="pill-time">{html.escape(s["time"])}</span>
              </div>
              <h1>{html.escape(s["title"])}</h1>
              <p class="subtitle">{html.escape(s["subtitle"])}</p>
              <div class="content-card">
                <ul>{bullets_li}</ul>
              </div>
              <div class="notes-box" hidden>
                <strong>Speaker Notes:</strong> {html.escape(s["notes"])}
              </div>
            </section>
            """
        )

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>SIGNOVA — 60-Min Technical Jury Presentation</title>
  <style>
    :root {{
      --bg: #070b14;
      --card: rgba(17, 25, 45, 0.85);
      --border: rgba(148, 163, 184, 0.2);
      --cyan: #06b6d4;
      --indigo: #6366f1;
      --text: #f8fafc;
      --muted: #94a3b8;
    }}
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{
      background: radial-gradient(circle at 15% 15%, rgba(99,102,241,0.16), transparent 40%),
                  radial-gradient(circle at 85% 85%, rgba(6,182,212,0.14), transparent 40%), var(--bg);
      color: var(--text);
      font-family: "Inter", "Segoe UI", system-ui, sans-serif;
      height: 100vh;
      overflow: hidden;
      display: flex;
      flex-direction: column;
    }}
    .progress-bar {{
      height: 4px;
      background: linear-gradient(90deg, var(--cyan), var(--indigo));
      transition: width 0.25s ease;
    }}
    .deck {{
      flex: 1;
      position: relative;
      display: flex;
      align-items: center;
      justify-content: center;
      padding: 32px 48px;
    }}
    .slide {{
      display: none;
      width: 100%;
      max-width: 1120px;
      animation: fadeIn 0.25s ease;
      position: relative;
    }}
    .slide.active {{ display: block; }}
    @keyframes fadeIn {{ from {{ opacity: 0; transform: translateY(8px); }} to {{ opacity: 1; transform: translateY(0); }} }}
    .cover-slide {{ text-align: center; }}
    .cover-logo {{ width: 170px; border-radius: 16px; border: 1px solid rgba(6,182,212,0.4); margin-bottom: 18px; }}
    .corner-logo {{ position: absolute; top: 0; right: 0; width: 58px; border-radius: 10px; border: 1px solid var(--border); }}
    .slide-meta {{ display: flex; gap: 10px; margin-bottom: 14px; justify-content: flex-start; }}
    .cover-slide .slide-meta {{ justify-content: center; }}
    .pill-section, .pill-time {{
      padding: 5px 12px; border-radius: 999px; font-size: 0.82rem; font-weight: 600;
      border: 1px solid var(--border); background: rgba(15,23,42,0.85); color: var(--cyan);
    }}
    .pill-time {{ color: #a5b4fc; }}
    h1 {{ font-size: 2.35rem; font-weight: 800; margin-bottom: 8px; line-height: 1.2; }}
    .cover-slide h1 {{ font-size: 3.4rem; background: linear-gradient(135deg, var(--cyan), var(--indigo)); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }}
    .subtitle {{ font-size: 1.15rem; color: var(--muted); margin-bottom: 24px; }}
    .content-card {{
      background: var(--card); border: 1px solid var(--border); border-radius: 18px;
      padding: 28px 34px; text-align: left; backdrop-filter: blur(12px);
    }}
    ul {{ list-style: none; display: flex; flex-direction: column; gap: 16px; }}
    li {{ font-size: 1.15rem; line-height: 1.5; padding-left: 24px; position: relative; }}
    li::before {{ content: "▸"; position: absolute; left: 0; color: var(--cyan); font-weight: 800; }}
    .notes-drawer {{
      background: rgba(10, 15, 29, 0.95); border-top: 1px solid var(--border);
      padding: 12px 32px; font-size: 0.92rem; color: #cbd5e1;
    }}
    .controls {{
      display: flex; justify-content: space-between; align-items: center;
      padding: 12px 32px; border-top: 1px solid var(--border); background: rgba(7,11,20,0.9);
      font-size: 0.88rem; color: var(--muted);
    }}
    .controls button {{
      padding: 7px 16px; border-radius: 8px; border: 1px solid var(--border);
      background: rgba(30,41,59,0.8); color: var(--text); font-weight: 600; cursor: pointer;
    }}
    .controls button:hover {{ border-color: var(--cyan); }}
  </style>
</head>
<body>
  <div id="progressBar" class="progress-bar" style="width: 4%"></div>
  <main class="deck">
    {"".join(slides_html)}
  </main>
  <div id="notesDrawer" class="notes-drawer" hidden></div>
  <footer class="controls">
    <div>SIGNOVA · 60-Min Technical Jury Defense (Press <strong>← / →</strong> to navigate, <strong>N</strong> for Speaker Notes)</div>
    <div style="display:flex; gap:10px; align-items:center;">
      <button id="toggleNotesBtn">Notes (N)</button>
      <button id="prevBtn">← Prev</button>
      <span id="counter">1 / {len(SLIDES)}</span>
      <button id="nextBtn">Next →</button>
    </div>
  </footer>
  <script>
    const slides = Array.from(document.querySelectorAll('.slide'));
    let current = 0;
    let showNotes = false;
    function render() {{
      slides.forEach((s, i) => s.classList.toggle('active', i === current));
      document.getElementById('counter').textContent = `${{current + 1}} / ${{slides.length}}`;
      document.getElementById('progressBar').style.width = `${{((current + 1) / slides.length) * 100}}%`;
      const drawer = document.getElementById('notesDrawer');
      drawer.innerHTML = slides[current].querySelector('.notes-box').innerHTML;
      drawer.hidden = !showNotes;
    }}
    function next() {{ if (current < slides.length - 1) {{ current++; render(); }} }}
    function prev() {{ if (current > 0) {{ current--; render(); }} }}
    document.getElementById('nextBtn').onclick = next;
    document.getElementById('prevBtn').onclick = prev;
    document.getElementById('toggleNotesBtn').onclick = () => {{ showNotes = !showNotes; render(); }};
    window.addEventListener('keydown', (e) => {{
      if (e.key === 'ArrowRight' || e.key === ' ') next();
      if (e.key === 'ArrowLeft') prev();
      if (e.key.toLowerCase() === 'n') {{ showNotes = !showNotes; render(); }}
    }});
    render();
  </script>
</body>
</html>
"""
    out_path = OUT_DIR / "SIGNOVA_Interactive_Slides.html"
    out_path.write_text(doc, encoding="utf-8")
    return out_path


if __name__ == "__main__":
    pptx_path = build_pptx()
    html_path = build_html()
    print(f"Generated: {pptx_path}")
    print(f"Generated: {html_path}")
