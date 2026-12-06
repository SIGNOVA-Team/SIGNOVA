(() => {
  const API_BASE =
    window.location.protocol === "file:" ? "http://127.0.0.1:8000/api/v1" : "/api/v1";

  const state = {
    backendOnline: false,
    sessionId: null,
    stream: null,
    frameTimer: null,
    frameCount: 0,
    lastArabic: "",
    lastEnglish: "",
  };

  const TRACK_LABELS = {
    arabsign: "ArabSign (Continuous ArSL)",
    isharah500: "Isharah-500 (SI ArSL)",
    how2sign: "How2Sign (Continuous ASL)",
    karsl502: "KArSL-502 (Isolated ArSL)",
    wlasl2000: "WLASL-2000 (Isolated ASL)",
  };

  const DEMO_PRESETS = {
    arabsign_greeting: {
      track: "arabsign",
      language: "ArSL",
      glosses: ["السلام", "عليكم", "رحمة", "الله", "بركة"],
      arabic: "السلام عليكم ورحمة الله وبركاته",
      english: "Peace, mercy, and blessings of Allah be upon you",
      confidence: 0.87,
      latencyMs: 12.4,
      status: "accepted",
      calibration: "arabsign_bilstm_ctc_v1",
      contract: {
        schema_version: "1.0.0",
        sign_language: "ArSL",
        is_research_only: true,
        confirmed: true,
        tts_handoff: { speakable: true, engine: "browser_web_speech_api", lang: "ar-EG" },
      },
    },
    arabsign_thanks: {
      track: "arabsign",
      language: "ArSL",
      glosses: ["شكرا", "جزيلا", "لكم"],
      arabic: "شكرا جزيلا لكم",
      english: "Thank you very much",
      confidence: 0.84,
      latencyMs: 11.8,
      status: "accepted",
      calibration: "arabsign_bilstm_ctc_v1",
      contract: {
        schema_version: "1.0.0",
        sign_language: "ArSL",
        is_research_only: true,
        confirmed: true,
        tts_handoff: { speakable: true, engine: "browser_web_speech_api", lang: "ar-EG" },
      },
    },
    isharah_sli: {
      track: "isharah500",
      language: "ArSL",
      glosses: ["أنا", "أتعلم", "لغة", "إشارة"],
      arabic: "أنا أتعلم لغة الإشارة",
      english: "I am learning sign language",
      confidence: 0.79,
      latencyMs: 42.1,
      status: "accepted",
      calibration: "sli_phone_v1_ctc_tta",
      contract: {
        schema_version: "1.0.0",
        sign_language: "ArSL",
        is_research_only: true,
        exact_match_benchmark: "67.50%",
        ger_benchmark: "26.67%",
        tts_handoff: { speakable: true, engine: "browser_web_speech_api", lang: "ar-SA" },
      },
    },
    karsl_uncertain: {
      track: "karsl502",
      language: "ArSL",
      glosses: ["يفكر (Top-1: 0.61)", "مروحة (Top-2: 0.08)", "واحد (Top-3: 0.04)"],
      arabic: "يفكر (مرشح بحثي غير مؤكد)",
      english: "Provisional research candidate: 'think' (status=uncertain, confirmed=false)",
      confidence: 0.6115,
      latencyMs: 9.2,
      status: "uncertain",
      calibration: "cnn502_validation_temperature_v1 (T=2.414)",
      contract: {
        status: "uncertain",
        confirmed: false,
        esl_eligible: false,
        candidate: { class_id: 181, label: "think", label_arabic: "يفكر", score: 0.6115 },
        tts_handoff: { speakable: false, reason: "uncertain_research_candidate" },
      },
    },
    wlasl_drink: {
      track: "wlasl2000",
      language: "ASL",
      glosses: ["drink (0.927)", "how (0.015)", "water (0.011)"],
      arabic: "يشرب (ترجمة إنجليزية: drink)",
      english: "drink",
      confidence: 0.927,
      latencyMs: 14.3,
      status: "ok",
      calibration: "wlasl2000_transformer_final",
      contract: {
        status: "ok",
        language: "ASL",
        dataset: "WLASL2000",
        text: "drink",
        confidence: 0.927,
        n_frames_used: 54,
        tts_handoff: { speakable: true, engine: "browser_web_speech_api", lang: "en-US" },
      },
    },
  };

  // DOM helpers
  const $ = (id) => document.getElementById(id);

  function setTabs() {
    document.querySelectorAll(".nav-tab").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll(".nav-tab").forEach((b) => b.classList.remove("active"));
        document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
        btn.classList.add("active");
        $(`tab-${btn.dataset.tab}`).classList.add("active");
      });
    });
  }

  async function checkBackend() {
    const pill = $("backendStatus");
    const text = $("backendStatusText");
    try {
      const res = await fetch(`${API_BASE}/health`);
      if (!res.ok) throw new Error("Health check failed");
      state.backendOnline = true;
      pill.classList.remove("offline");
      pill.classList.add("online");
      text.textContent = "Backend Online (FastAPI)";
      await refreshCapabilities();
    } catch {
      state.backendOnline = false;
      pill.classList.remove("online");
      pill.classList.add("offline");
      text.textContent = "Standalone Demo Mode";
    }
  }

  async function refreshCapabilities() {
    if (!state.backendOnline) {
      $("capsJsonOutput").textContent = JSON.stringify(
        {
          mode: "standalone_demo",
          note: "Start FastAPI server with `uvicorn backend.app.main:app` for live /api/v1/nlp/capabilities.",
        },
        null,
        2,
      );
      return;
    }
    try {
      const res = await fetch(`${API_BASE}/nlp/capabilities`);
      const data = await res.json();
      $("capsJsonOutput").textContent = JSON.stringify(data, null, 2);
    } catch (err) {
      $("capsJsonOutput").textContent = JSON.stringify({ error: String(err) }, null, 2);
    }
  }

  async function createSession() {
    const track = $("trackSelect").value;
    const isASL = track === "how2sign" || track === "wlasl2000";
    if (!state.backendOnline) {
      state.sessionId = `demo-${Math.random().toString(16).slice(2, 10)}`;
      $("sessionIdVal").textContent = `${state.sessionId} (Local)`;
      return;
    }
    try {
      const payload = {
        language_pair: isASL
          ? { sign_language: "ASL", spoken_language: "en" }
          : { sign_language: "ESL", spoken_language: "ar-EG" },
        client_locale: isASL ? "en" : "ar-EG",
      };
      const res = await fetch(`${API_BASE}/sessions`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      state.sessionId = data.session_id || "created";
      $("sessionIdVal").textContent = state.sessionId;
    } catch (err) {
      $("sessionIdVal").textContent = `Error: ${err.message}`;
    }
  }

  function speakText(text, lang) {
    if (!text || text === "—") return;
    if (!("speechSynthesis" in window)) {
      alert("Browser Web Speech API is not supported in this browser.");
      return;
    }
    window.speechSynthesis.cancel();
    const utterance = new SpeechSynthesisUtterance(text);
    utterance.lang = lang;
    utterance.rate = 0.96;
    window.speechSynthesis.speak(utterance);
  }

  function renderSignToTextResult(result) {
    const chips = $("glossChips");
    chips.innerHTML = "";
    result.glosses.forEach((g) => {
      const el = document.createElement("span");
      el.className = "gloss-chip";
      el.textContent = g;
      chips.appendChild(el);
    });

    state.lastArabic = result.arabic;
    state.lastEnglish = result.english;
    $("arabicOutput").textContent = result.arabic;
    $("englishOutput").textContent = result.english;
    $("confidenceVal").textContent = `${(result.confidence * 100).toFixed(1)}% (${result.calibration})`;
    $("latencyVal").textContent = `${result.latencyMs} ms`;
    $("pipelineModeBadge").textContent = result.status.toUpperCase();
    $("pipelineModeBadge").className =
      result.status === "uncertain" ? "badge warn" : "badge success";
    $("s2tJsonOutput").textContent = JSON.stringify(result.contract, null, 2);

    if ($("autoSpeakToggle").checked && result.contract?.tts_handoff?.speakable !== false) {
      if (result.language === "ASL") {
        speakText(result.english, "en-US");
      } else {
        speakText(result.arabic, "ar-EG");
      }
    }
  }

  function drawOverlayHud() {
    const canvas = $("overlayCanvas");
    const video = $("webcamVideo");
    if (!canvas || !video) return;
    const ctx = canvas.getContext("2d");
    canvas.width = video.videoWidth || 640;
    canvas.height = video.videoHeight || 360;
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    // Draw subtle CV ROI guide box (matches WLASL/ArabSign centered signer crop)
    const cw = Math.min(canvas.width, Math.floor(canvas.height * 0.9));
    const x1 = Math.floor((canvas.width - cw) / 2);
    ctx.strokeStyle = "rgba(6, 182, 212, 0.7)";
    ctx.lineWidth = 2;
    ctx.setLineDash([8, 6]);
    ctx.strokeRect(x1, 16, cw, canvas.height - 32);
    ctx.setLineDash([]);
  }

  async function startCamera() {
    try {
      state.stream = await navigator.mediaDevices.getUserMedia({
        video: { width: 1280, height: 720 },
        audio: false,
      });
      const video = $("webcamVideo");
      video.srcObject = state.stream;
      $("videoPlaceholder").style.display = "none";
      $("startCamBtn").disabled = true;
      $("stopCamBtn").disabled = false;
      $("cvStateBadge").textContent = "Streaming";
      $("cvStateBadge").className = "badge success";
      state.frameCount = 0;

      state.frameTimer = setInterval(() => {
        state.frameCount += 1;
        $("hudFps").textContent = `30 FPS | ${state.frameCount * 3} Frames`;
        drawOverlayHud();
      }, 100);
    } catch (err) {
      alert(`Could not access webcam: ${err.message}`);
    }
  }

  function stopCamera() {
    if (state.frameTimer) {
      clearInterval(state.frameTimer);
      state.frameTimer = null;
    }
    if (state.stream) {
      state.stream.getTracks().forEach((t) => t.stop());
      state.stream = null;
    }
    const video = $("webcamVideo");
    video.srcObject = null;
    video.removeAttribute("src");
    $("videoPlaceholder").style.display = "block";
    $("startCamBtn").disabled = false;
    $("stopCamBtn").disabled = true;
    $("cvStateBadge").textContent = "Idle";
    $("cvStateBadge").className = "badge";
    $("hudFps").textContent = "0 FPS | 0 Frames";
  }

  function handleVideoUpload(e) {
    const file = e.target.files?.[0];
    if (!file) return;
    stopCamera();
    const video = $("webcamVideo");
    video.src = URL.createObjectURL(file);
    video.loop = true;
    video.play();
    $("videoPlaceholder").style.display = "none";
    $("stopCamBtn").disabled = false;
    $("cvStateBadge").textContent = `Clip: ${file.name}`;
    $("cvStateBadge").className = "badge indigo";
  }

  async function runTextToSign() {
    const text = $("t2sInput").value.trim();
    const signLang = $("t2sSignLang").value;
    const spokenLang = $("t2sSpokenLang").value;
    if (!text) return;

    if (state.backendOnline) {
      try {
        const reqId = `ui-${Date.now()}`;
        const [normRes, analyzeRes, t2sRes] = await Promise.all([
          fetch(`${API_BASE}/nlp/normalize`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              request_id: `${reqId}-norm`,
              text,
              language_hint: spokenLang,
              include_language_detection: true,
            }),
          }),
          fetch(`${API_BASE}/nlp/analyze`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              request_id: `${reqId}-ana`,
              text,
              language_hint: spokenLang,
              include_language_detection: true,
            }),
          }),
          fetch(`${API_BASE}/nlp/text-to-sign`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              request_id: `${reqId}-t2s`,
              session_id: state.sessionId,
              source_text: text,
              sign_language: signLang,
              spoken_language: spokenLang,
              is_research_only: signLang === "ArSL",
            }),
          }),
        ]);

        const norm = await normRes.json();
        const ana = await analyzeRes.json();
        const t2s = await t2sRes.json();

        $("normDisplayVal").textContent = norm.normalized?.display_form || text;
        $("detectedLangVal").textContent =
          ana.language_detection?.detected_language || spokenLang;
        const isQ = ana.analysis?.is_question ? "Question" : "Statement";
        const isNeg = ana.analysis?.has_negation ? "Negated" : "Affirmative";
        $("lingFlagsVal").textContent = `${isQ} · ${isNeg}`;

        const chips = $("t2sGlossChips");
        chips.innerHTML = "";
        const glosses = t2s.ordered_glosses || text.split(/\s+/);
        glosses.forEach((g) => {
          const el = document.createElement("span");
          el.className = "gloss-chip";
          el.textContent = g;
          chips.appendChild(el);
        });

        const playable = Boolean(t2s.avatar_payload?.playable);
        $("avatarPlayableBadge").textContent = `playable: ${playable}`;
        $("avatarPlayableBadge").className = playable ? "badge success" : "badge warn";
        $("t2sJsonOutput").textContent = JSON.stringify(t2s, null, 2);
        return;
      } catch (err) {
        $("t2sJsonOutput").textContent = JSON.stringify({ error: String(err) }, null, 2);
      }
    }

    // Standalone Demo Fallback
    const tokens = text.replace(/[؟?!.,]/g, "").split(/\s+/).filter(Boolean);
    $("normDisplayVal").textContent = text;
    $("detectedLangVal").textContent = /[\u0600-\u06FF]/.test(text) ? "ar-EG" : "en";
    $("lingFlagsVal").textContent = /[؟?]/.test(text) ? "Question" : "Statement";
    const chips = $("t2sGlossChips");
    chips.innerHTML = "";
    tokens.forEach((t) => {
      const el = document.createElement("span");
      el.className = "gloss-chip";
      el.textContent = t;
      chips.appendChild(el);
    });
    $("t2sJsonOutput").textContent = JSON.stringify(
      {
        mode: "standalone_preview",
        sign_language: signLang,
        grammar_rule:
          signLang === "ESL"
            ? "esl_topic_comment_wh_neg_final"
            : "asl_topic_comment_wh_final",
        ordered_glosses: tokens,
        avatar_payload: {
          schema_version: "1.0.0",
          playable: false,
          reason: "3D sign animation assets external (BLK-02)",
        },
      },
      null,
      2,
    );
  }

  // Wire events
  window.addEventListener("DOMContentLoaded", () => {
    setTabs();
    checkBackend();

    $("trackSelect").addEventListener("change", (e) => {
      $("hudTrack").textContent = `Track: ${TRACK_LABELS[e.target.value]}`;
    });
    $("createSessionBtn").addEventListener("click", createSession);
    $("startCamBtn").addEventListener("click", startCamera);
    $("stopCamBtn").addEventListener("click", stopCamera);
    $("videoUploadInput").addEventListener("change", handleVideoUpload);
    $("runInferenceBtn").addEventListener("click", () => {
      const track = $("trackSelect").value;
      const presetKey =
        track === "isharah500"
          ? "isharah_sli"
          : track === "karsl502"
            ? "karsl_uncertain"
            : track === "wlasl2000" || track === "how2sign"
              ? "wlasl_drink"
              : "arabsign_greeting";
      renderSignToTextResult(DEMO_PRESETS[presetKey]);
    });

    document.querySelectorAll(".preset-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const preset = DEMO_PRESETS[btn.dataset.preset];
        if (preset) {
          $("trackSelect").value = preset.track;
          $("hudTrack").textContent = `Track: ${TRACK_LABELS[preset.track]}`;
          renderSignToTextResult(preset);
        }
      });
    });

    $("speakArBtn").addEventListener("click", () => speakText(state.lastArabic, "ar-EG"));
    $("speakEnBtn").addEventListener("click", () => speakText(state.lastEnglish, "en-US"));

    $("runT2SBtn").addEventListener("click", runTextToSign);
    $("sampleArT2SBtn").addEventListener("click", () => {
      $("t2sSignLang").value = "ESL";
      $("t2sSpokenLang").value = "ar-EG";
      $("t2sInput").value = "السلام عليكم كيف حالك اليوم؟";
      runTextToSign();
    });
    $("sampleEnT2SBtn").addEventListener("click", () => {
      $("t2sSignLang").value = "ASL";
      $("t2sSpokenLang").value = "en";
      $("t2sInput").value = "Hello, where is the nearest hospital?";
      runTextToSign();
    });
    $("refreshCapsBtn").addEventListener("click", refreshCapabilities);
  });
})();
