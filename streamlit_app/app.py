from __future__ import annotations

import json
import html
import tempfile
import time
from datetime import datetime
from pathlib import Path

import streamlit as st

from streamlit_app.services.datasets import DATASETS, load_split_counts
from streamlit_app.services.model_registry import inventory
from streamlit_app.ui import graphics
from streamlit_app.ui.theme import apply_theme


st.set_page_config(page_title="SIGNOVA · Every Gesture, a Connection", page_icon="✳", layout="wide",
                   initial_sidebar_state="expanded")

PAGES = ("Home", "Recognition Studio", "Model Hub", "Dataset Explorer", "Technology",
         "Research & Evaluation", "About SIGNOVA")

AR_NAV = {"Home": "الرئيسية", "Recognition Studio": "مساحة التعرّف", "Model Hub": "مركز النماذج",
          "Dataset Explorer": "استكشاف البيانات", "Technology": "التقنية والبنية",
          "Research & Evaluation": "البحث والتقييم", "About SIGNOVA": "عن SIGNOVA"}
AR_TITLES = {
    "A workspace for real recognition": ("مساحة تعرّف حقيقية", "اختر نموذجًا متاحًا، ثم قدّم إدخالًا متوافقًا وراجع النتيجة وسياقها البحثي."),
    "The systems behind SIGNOVA": ("الأنظمة وراء SIGNOVA", "استكشف التنفيذ والبيانات والمهمة والتوافر وسياق التقييم لكل مسار بحثي."),
    "Five datasets. Different research questions.": ("خمس مجموعات بيانات وأسئلة بحثية مختلفة", "تعرض الأعداد والمهام وفق سجلات المشروع، دون تضمين عينات خام أو مقيّدة."),
    "A modular recognition pipeline": ("خط تعرّف معياري", "تجربة موحدة؛ ومعالجة ونماذج خاصة بكل مجموعة بيانات."),
    "Results with their full context": ("النتائج في سياقها الكامل", "كل مقياس يخص تقييمًا موثقًا بعينه، وليس نتيجة عامة للمنصة."),
    "Communication with context": ("تواصل مع سياق واضح", "مشروع بحث تخرج يستكشف الرؤية الحاسوبية ونماذج التسلسل لدعم إتاحة لغات الإشارة."),
}


def html_block(markup: str) -> None:
    st.markdown(markup, unsafe_allow_html=True)


def is_arabic() -> bool:
    return st.session_state.get("ui_language") == "العربية"


def go(page: str) -> None:
    """Navigation callback. Runs before widgets are drawn, so the sidebar stays in sync."""
    st.session_state.page = page


def story(items) -> None:
    html_block('<ol class="story">' + "".join(f"<li><h3>{h}</h3><p>{b}</p></li>" for h, b in items) + "</ol>")


def compare(rows) -> None:
    """Horizontal bars. rows: (label, percent, highlighted)."""
    html_block('<div class="compare">' + "".join(
        f'<div class="row {"best" if best else ""}"><span>{label}</span><div class="track"><i style="--w:{value}%"></i></div><b>{value:g}%</b></div>'
        for label, value, best in rows) + "</div>")


def ui(en: str, ar: str) -> str:
    return ar if is_arabic() else en


@st.cache_data(ttl=3600)
def cached_split_counts() -> dict[str, dict[str, int]]:
    return load_split_counts()


def title(heading: str, subtitle: str) -> None:
    if is_arabic() and heading in AR_TITLES:
        heading, subtitle = AR_TITLES[heading]
    html_block(f'<div class="intro"><h1>{heading}</h1><p>{subtitle}</p></div>')


def render_home() -> None:
    left, right = st.columns([1, 1.15], gap="large", vertical_alignment="center")
    with left:
        first, second = ui("Every Gesture.", "كل إشارة،"), ui("A Meaningful Connection.", "تواصلٌ ذو معنى.")
        sub = ui("Turning movement into meaning.", "من الحركة إلى المعنى.")
        body = ui("A research platform for sign language recognition. Each language and model keeps its own identity and evaluation.",
                  "منصة بحثية للتعرّف على لغات الإشارة، تحافظ على خصوصية كل لغة ونموذج وتقييمه.")
        html_block(f'<div class="hero"><h1><span>{first}</span><span>{second}</span></h1><p class="sub">{sub}</p><p>{body}</p></div>')
        a, b = st.columns(2)
        a.button(ui("Start Recognition", "ابدأ التعرّف"), type="primary", use_container_width=True,
                 on_click=go, args=("Recognition Studio",))
        b.button(ui("Explore Technology", "استكشف التقنية"), use_container_width=True, on_click=go, args=("Technology",))
    with right:
        note = ui("Conceptual illustration, not live model output.", "رسم توضيحي، وليس مخرجات نموذج.")
        html_block(f'<div class="stage">{graphics.hero(is_arabic())}</div><p class="caption">{note}</p>')

    ready = sum(1 for _, _, ok, _ in inventory() if ok)
    stats = (("5", ui("datasets represented", "مجموعات بيانات")),
             ("2", ui("task types: continuous and isolated", "نوعان من المهام: متصلة ومنفردة")),
             ("490", ui("known sentences in the Isharah-500 SLI recognizer", "جملة معروفة في نموذج Isharah-500 SLI")),
             (str(ready), ui("inference engines ready on this machine", "محركات جاهزة على هذا الجهاز")))
    html_block('<div class="stats">' + "".join(
        f'<div class="stat"><b class="count" style="--to:{v}" role="img" aria-label="{v}"></b><span>{label}</span></div>'
        for v, label in stats) + "</div>")

    st.subheader(ui("Distinct sign languages, one platform", "لغات إشارة متمايزة في منصة واحدة"))
    tracks = "".join(f'<div class="lang"><h3>{d.name}</h3><p>{d.language}<br>{d.task} recognition</p></div>' for d in DATASETS)
    html_block(f'<div class="langs">{tracks}</div>')
    st.caption("Saudi Sign Language, ArSL / Pan-Arab, KArSL and ASL remain distinct systems. No Egyptian Sign Language model is verified in this checkout.")

    st.subheader(ui("How it works", "كيف تعمل"))
    story((("Choose a language system", "Only models whose assets and runtime are detected can be selected."),
           ("Provide a recording", "Upload a video, or a source-compatible Pose file where the model needs one."),
           ("Run the matching pipeline", "Preprocessing, features and decoding are specific to each model."),
           ("Review the output in context", "Read the result with its mode, alternatives and limitations.")))
    html_block('<div class="footer"><div><b>SIGNOVA</b><br>Every Gesture. A Meaningful Connection.</div><div>A graduation research project.<br>Not a qualified interpreting tool.</div></div>')


def render_result() -> None:
    result = st.session_state.get("recognition_result")
    if not result:
        message = ui("Your result will appear here after a real recognition run.", "ستظهر النتيجة هنا بعد تشغيل التعرّف فعليًا.")
        html_block(f'<div class="empty">{graphics.small_hand()}<p>{message}</p></div>')
        return
    st.subheader(ui("Recognition result", "نتيجة التعرّف"))
    text = str(result.get("text") or result.get("gloss") or result.get("label")
               or "No text output provided by this model.")
    language = str(result.get("language", ""))
    arabic = "ARABIC" in language.upper() or "SAUDI" in language.upper()
    css, direction = ("arabic", "rtl") if arabic else ("", "ltr")
    html_block(f'<div class="panel result"><p>{html.escape(str(result.get("model_name", "")))} · {html.escape(language)}</p>'
               f'<div class="{css}" dir="{direction}"><h3 class="{css}">{html.escape(text)}</h3></div></div>')
    if st.session_state.get("result_note"):
        st.warning(st.session_state.result_note)

    gloss = str(result.get("gloss") or "")
    if gloss:
        st.markdown(ui("**Gloss tokens**", "**مفردات الإشارة**"))
        chips = "".join(f'<span class="chip" style="animation-delay:{i * .08:.2f}s">{html.escape(t)}</span>'
                        for i, t in enumerate(gloss.split()))
        html_block(f'<div class="chips {"rtl" if arabic else ""}">{chips}</div>')
    if result.get("raw_gloss") is not None:
        raw_col, best_col = st.columns(2)
        raw_col.markdown(ui("**Raw (greedy) decoding**", "**الفك الأولي**"))
        raw_col.code(str(result["raw_gloss"]) or "(empty)", language=None)
        best_col.markdown(ui(f"**Output of {result.get('mode', 'selected')} mode**", "**ناتج الوضع المختار**"))
        best_col.code(gloss or "(empty)", language=None)
    if result.get("alternatives"):
        st.markdown(ui("**Alternative predictions**", "**تنبؤات بديلة**"))
        st.dataframe(result["alternatives"], hide_index=True, use_container_width=True)
        st.caption("Scores are model ranking scores. They are not calibrated confidence or probability of being correct.")

    facts = [(label, result[key]) for key, label in (("processing_time_seconds", "Processing time (s)"),
             ("frames", "Video frames"), ("model_frames", "Model frames"), ("mode", "Mode")) if key in result]
    if facts:
        for column, (label, value) in zip(st.columns(len(facts)), facts):
            column.metric(label, value)

    st.markdown(ui("**Copy text** (use the copy icon)", "**انسخ النص** (أيقونة النسخ)"))
    st.code(text, language=None)
    payload = json.dumps(result, ensure_ascii=False, indent=2, default=str)
    st.download_button(ui("Download result JSON", "تنزيل النتيجة"), payload,
                       file_name="signova_result.json", mime="application/json")
    again, clear = st.columns(2)
    again.button(ui("Start another recognition", "تعرّف جديد"), key="another_recognition",
                 on_click=reset_result, args=(True,))
    clear.button(ui("Clear result", "مسح النتيجة"), on_click=reset_result, args=(False,))
    with st.expander(ui("Technical details", "تفاصيل تقنية")):
        st.code(payload, language="json")


def reset_result(new_upload: bool) -> None:
    st.session_state.recognition_result = None
    st.session_state.result_note = ""
    if new_upload:
        st.session_state.upload_nonce += 1


def keep_valid(key: str, options: list) -> None:
    if key in st.session_state and st.session_state[key] not in options:
        del st.session_state[key]


def render_studio() -> None:
    title("A workspace for real recognition", "Choose an available model, provide an input it supports, and inspect the output with its research context.")
    ready = [(spec, adapter) for spec, adapter, ok, _ in inventory() if ok]
    if not ready:
        html_block(f'<div class="empty">{graphics.small_hand()}<h3>No inference engines are ready on this machine</h3><p>A model is enabled only after its assets and runtime dependencies are detected. No sample or placeholder prediction is shown.</p></div>')
        st.subheader("What will unlock this workspace")
        for spec, _, _, missing in inventory():
            with st.expander(f"{spec.name} · {spec.state}"):
                st.write(spec.limitation)
                st.caption("Missing locally: " + (", ".join(missing) if missing else "adapter is documented as research-only"))
        render_result()
        if st.session_state.recognition_history:
            with st.expander(ui("Session-only history", "سجل هذه الجلسة")):
                for record in st.session_state.recognition_history[:10]:
                    output = record["output"].get("text", record["output"].get("gloss", "Result"))
                    st.write(f"{record['at']} · {record['model']} · {output}")
        return

    input_panel, output_panel = st.columns([1, 1.05], gap="large")
    with input_panel:
        st.subheader(ui("Input", "الإدخال"))
        languages = sorted({spec.language for spec, _ in ready})
        keep_valid("studio_language", languages)
        selected_language = st.selectbox(ui("Sign language", "لغة الإشارة"), languages, key="studio_language")
        language_models = [(s, a) for s, a in ready if s.language == selected_language]
        tasks = sorted({s.task for s, _ in language_models})
        keep_valid("studio_task", tasks)
        selected_task = st.selectbox(ui("Recognition task", "مهمة التعرّف"), tasks, key="studio_task")
        spec_by_name = {s.name: (s, a) for s, a in language_models if s.task == selected_task}
        keep_valid("studio_model", list(spec_by_name))
        selected_name = st.selectbox(ui("Available model", "النموذج المتاح"), list(spec_by_name), key="studio_model")
        spec, adapter = spec_by_name[selected_name]
        html_block(f'<div class="chipline"><span class="tag ready">{ui("Model ready", "النموذج جاهز")}</span><span class="tag">{spec.dataset}</span><span class="tag">{spec.architecture}</span></div>')
        mode = st.selectbox(ui("Recognition mode", "وضع التعرّف"), spec.modes) if spec.modes else None
        accept = ["pose"] if spec.input_kind == "pose" else ["mp4", "mov", "avi", "mkv", "webm"]
        nonce = st.session_state.upload_nonce
        uploaded = st.file_uploader(ui("Drop a compatible file here", "اسحب ملفًا متوافقًا إلى هنا"),
                                    type=accept, key=f"studio_upload_{nonce}")
        run = False
        valid = False
        if uploaded:
            st.caption(f"{uploaded.name} · {uploaded.size / (1024 * 1024):.1f} MB")
            st.button(ui("Remove file", "إزالة الملف"), key=f"remove_upload_{nonce}", on_click=reset_result, args=(True,))
            if Path(uploaded.name).suffix.lower().lstrip(".") not in accept:
                st.error("This file extension is not supported by the selected model.")
            elif uploaded.size == 0:
                st.error("This file is empty. Choose a valid video or Pose file.")
            elif uploaded.size > 300 * 1024 * 1024:
                st.error("This upload is over the 300 MB demo limit. Choose a smaller file.")
            else:
                valid = True
                if spec.input_kind == "video":
                    st.video(uploaded.getvalue())
                else:
                    st.info("This model accepts source-compatible .pose files.")
                run = st.button(ui("Start recognition", "ابدأ التعرّف"), type="primary",
                                key="run_recognition", use_container_width=True)

    with output_panel:
        slot = st.empty()
        if run and valid:
            # Clear the earlier result so a failed run never looks like it succeeded.
            reset_result(False)
            slot.markdown(f'<div class="processing">{graphics.small_hand()}<h3>{ui("Processing your recording", "تجري معالجة التسجيل")}</h3>'
                          f'<p>{ui("This animation is decorative. It does not show progress or processing stages.", "هذه الحركة للزينة فقط ولا تمثّل مدى التقدّم.")}</p></div>',
                          unsafe_allow_html=True)
            temp_path = None
            started = time.perf_counter()
            try:
                with tempfile.NamedTemporaryFile(prefix="signova_", suffix=Path(uploaded.name).suffix.lower(),
                                                 delete=False) as temp:
                    temp_path = Path(temp.name)
                    temp.write(uploaded.getvalue())
                result = adapter.predict(temp_path, mode)
                result["processing_time_seconds"] = round(time.perf_counter() - started, 3)
                result["model_name"] = spec.name
                result["language"] = spec.language
                st.session_state.recognition_result = result
                st.session_state.result_note = spec.limitation
                st.session_state.recognition_history.insert(0, {"at": datetime.now().isoformat(timespec="seconds"),
                                                                "model": spec.name, "output": result})
            except Exception as exc:
                st.error("Recognition could not be completed. Check the file and selected model, then try again.")
                with st.expander("Technical details"):
                    st.code(str(exc))
            finally:
                slot.empty()
                if temp_path:
                    temp_path.unlink(missing_ok=True)
        render_result()

    if st.session_state.recognition_history:
        with st.expander(ui("Session-only history", "سجل هذه الجلسة")):
            for record in st.session_state.recognition_history[:10]:
                st.write(f"{record['at']} · {record['model']} · {record['output'].get('text', record['output'].get('gloss', 'Result'))}")


def open_in_studio(spec) -> None:
    st.session_state.page = "Recognition Studio"
    st.session_state.studio_language = spec.language
    st.session_state.studio_task = spec.task
    st.session_state.studio_model = spec.name


def render_models() -> None:
    title("The systems behind SIGNOVA", "Explore implementation, dataset, task, availability and evaluation context for each team research track.")
    search_col, filter_col = st.columns([2, 1])
    query = search_col.text_input(ui("Filter by model, dataset or language", "ابحث حسب النموذج أو البيانات أو اللغة"), placeholder="Try ASL or Isharah")
    show = filter_col.selectbox(ui("Availability", "حالة التوافر"), ["All systems", "Ready for inference", "Requires assets", "Research only"])
    shown = 0
    for spec, _, available, missing in inventory():
        if query and query.casefold() not in f"{spec.name} {spec.dataset} {spec.language}".casefold():
            continue
        kind = "ready" if available else ("research" if spec.state == "Research only" else "missing")
        status = {"ready": "Ready", "research": "Research only", "missing": "Requires assets"}[kind]
        wanted = {"Ready for inference": "ready", "Requires assets": "missing", "Research only": "research"}.get(show)
        if wanted and kind != wanted:
            continue
        shown += 1
        modes = ", ".join(spec.modes) if spec.modes else "model-specific"
        specs = (("Architecture", spec.architecture), ("Input and mode", f"{spec.input_kind.upper()} · {modes}"),
                 ("Evaluation context", spec.evaluation), ("Limitation", spec.limitation))
        html_block(f'<div class="model {kind}"><span class="tag {kind}">{status}</span><h3>{spec.name}</h3>'
                   f'<p>{spec.language} · {spec.dataset} · {spec.task}</p><dl class="specs">'
                   + "".join(f"<div><dt>{k}</dt><dd>{html.escape(str(v))}</dd></div>" for k, v in specs) + "</dl></div>")
        if missing:
            st.caption("Readiness checks: " + ", ".join(missing))
        if available:
            st.button("Open in Recognition Studio", key=f"open_{spec.id}", type="primary", on_click=open_in_studio, args=(spec,))
        with st.expander(f"Implementation references: {spec.name}"):
            st.code(json.dumps({"adapter": spec.id, "checkpoint_ready": available, "input_contract": spec.input_kind,
                                "runtime_requirements": list(spec.runtime), "model_size": spec.model_size,
                                "readiness_gaps": list(missing)}, indent=2, default=str), language="json")
    if not shown:
        st.info("No systems match. Clear the search or choose All systems.")


def render_datasets() -> None:
    title("Five datasets. Different research questions.", "Dataset scale and task are shown from repository records and cards. Raw or restricted samples are never embedded in this explorer.")
    rows = []
    for dataset in DATASETS:
        count = int("".join(ch for ch in dataset.samples.split()[0] if ch.isdigit()) or 0)
        if count:
            rows.append({"Dataset": dataset.name, "Records": count, "Task": dataset.task, "Language": dataset.language})
    cards = "".join(f'<div class="lang"><h3>{d.name}</h3><p><b>{d.samples}</b><br>{d.language}<br>{d.task}<br>Signers: {d.signers}</p></div>' for d in DATASETS)
    html_block(f'<div class="langs">{cards}</div>')
    st.subheader("Record counts documented in this checkout")
    st.bar_chart(rows, x="Dataset", y="Records", color="#8b7cf6", horizontal=True)
    st.caption("Counts use different units where indicated (video records, sentence records, or inventory records); compare with that context.")
    split_counts = cached_split_counts()
    chartable_splits = {name: counts for name, counts in split_counts.items() if len(counts) > 1}
    if chartable_splits:
        selected_split_dataset = st.selectbox("Inspect a split manifest", list(chartable_splits), key="dataset_split")
        split_rows = [{"Split": split.title(), "Records": count}
                      for split, count in chartable_splits[selected_split_dataset].items()]
        st.bar_chart(split_rows, x="Split", y="Records", color="#3ee6e0")
        st.caption(f"Split counts for {selected_split_dataset} only; this view follows its repository manifest and does not imply cross-dataset comparability.")
    for dataset in DATASETS:
        with st.expander(f"{dataset.name} · {dataset.language} · {dataset.task}", expanded=False):
            a, b, c = st.columns(3)
            a.markdown(f"**Samples / records**\n\n{dataset.samples}")
            b.markdown(f"**Classes / sentences**\n\n{dataset.classes}")
            c.markdown(f"**Signers**\n\n{dataset.signers}")
            st.markdown(f"**Representation:** {dataset.representation}  \n**Splits:** {dataset.split}  \n**Source:** [{dataset.source}]({dataset.source})  \n**Access:** {dataset.access}")
            st.info(dataset.note)
    st.subheader("Why dataset boundaries matter")
    st.write("ArSL, Saudi Sign Language, Kuwaiti Arabic Sign Language and ASL are separate linguistic systems and benchmarks. A model trained for one dataset cannot be presented as supporting another. Isolated-sign classification predicts one vocabulary item; continuous recognition decodes a sequence. Neither automatically means natural-language translation.")


STAGES = (
    ("Video input", "A recorded clip becomes an ordered sequence of frames.",
     "Isharah-500, ArabSign and WLASL accept video. KArSL takes a source-compatible .pose file instead."),
    ("Feature extraction", "Frames become landmarks: positions that describe hands and body over time.",
     "Isharah-500 SLI: MediaPipe Holistic V2 to 356-D SF1 features. ArabSign and How2Sign: 126-D hand keypoints. KArSL: frozen 32 × 150 Pose preprocessing."),
    ("Neural network", "A model reads how the features change over time.",
     "Isharah-500 SLI: ONNX CTC model. ArabSign and How2Sign: BiLSTM. KArSL: SignCNN502. WLASL: Transformer, which uses attention; do not assume the others do."),
    ("Decoding", "Model scores become a gloss sequence or a ranked label. CTC removes blanks and merges repeats.",
     "Isharah-500 SLI: greedy, exact candidate-constrained, or temporal test-time augmentation (speeds 0.8, 1.0, 1.2). ArabSign and How2Sign: CTC greedy. KArSL: temperature-scaled top-k, always marked uncertain."),
    ("Recognized output", "The model returns gloss or text. Recognition is not the same as translation.",
     "Output fields depend on the adapter. Unavailable models produce no output."),
)


def render_technology() -> None:
    title("A modular recognition pipeline", "The overall flow is shared; preprocessing and model details are specific to each dataset.")
    names = [name for name, _, _ in STAGES]
    chosen = st.radio("Explore a stage", names, horizontal=True, key="tech_stage")
    index = names.index(chosen)
    art, words = st.columns([1.2, 1], gap="large", vertical_alignment="center")
    with art:
        html_block(f'<div class="stage">{graphics.stage_art(index)}</div><p class="caption">Conceptual illustration. These are not real frames, features or activations.</p>')
    with words:
        _, plain, detail = STAGES[index]
        html_block(f'<div class="panel result"><h3>{chosen}</h3><p>{plain}</p><p>{detail}</p></div>')
    st.subheader("Research pipelines")
    pipelines = (
        ("Isharah-500 · SASL", "Video → MediaPipe Holistic V2 → SF1 features (356-D) → SLI Phone V1 → CTC decoding / temporal TTA → Arabic gloss/text lookup", "Continuous · recorded video · research prototype"),
        ("ArabSign · ArSL", "Video → 126-D hand keypoints → interpolation and normalization → BiLSTM → CTC → gloss sequence", "Continuous · checkpoint absent in this checkout"),
        ("How2Sign · ASL", "Multimodal dataset metadata → 126-D hand keypoint pipeline → BiLSTM → CTC → gloss sequence", "Continuous · checkpoint absent in this checkout"),
        ("KArSL-502 · KArSL", "Source-compatible Pose → frozen 32 × 150 preprocessing → SignCNN502 → temperature-scaled top-k → uncertain research output", "Isolated · Pose contract · never a confirmed translation"),
        ("WLASL-2000 · ASL", "Video → signer crop / keypoints → isolated-sign classifier → ranked glosses", "Isolated · reference pipeline · checkpoint absent here"),
    )
    for name, flow, caveat in pipelines:
        with st.expander(f"{name} · {caveat}"):
            story((step, "") for step in flow.split(" → "))
    st.info("The original BiGRU-CTC, feature engineering, training scripts and experiments remain in their research modules. This frontend does not modify or retrain them.")


def render_analytics() -> None:
    title("Results with their full context", "Metrics below belong to individual documented evaluations. They are not platform-wide scores and should not be compared across different protocols.")
    f1, f2, f3, f4 = st.columns([1.45, 1, 1, 1.3])
    with f1:
        model_filter = st.selectbox("Dataset / model", ["All documented tracks", "Isharah-500 SLI",
            "Isharah-500 BiGRU / Double CoSign", "KArSL-502 SignCNN502", "WLASL-2000 Transformer",
            "ArabSign BiLSTM-CTC", "How2Sign BiLSTM-CTC"], key="analytics_model")
    with f2:
        split_filter = st.selectbox("Evaluation split", ["All documented splits", "Test", "Validation", "Development / pilot"], key="analytics_split")
    with f3:
        metric_filter = st.selectbox("Metric", ["All reported metrics", "Accuracy", "Error rate", "Top-5", "Training loss"], key="analytics_metric")
    with f4:
        experiment_filter = st.selectbox("Experiment", ["All experiments", "SLI final test", "SLI development decoding",
            "Original BiGRU-CTC", "Double CoSign", "Hand-centric SI baseline", "KArSL frozen CNN",
            "WLASL Transformer", "ArabSign BiLSTM", "How2Sign pilot"], key="analytics_experiment")

    all_tracks = model_filter == "All documented tracks"
    show_sli = all_tracks or model_filter == "Isharah-500 SLI"
    show_isharah_baselines = all_tracks or model_filter == "Isharah-500 BiGRU / Double CoSign"
    show_karsl = all_tracks or model_filter == "KArSL-502 SignCNN502"
    show_wlasl = all_tracks or model_filter == "WLASL-2000 Transformer"
    show_arabsign = all_tracks or model_filter == "ArabSign BiLSTM-CTC"
    show_how2sign = all_tracks or model_filter == "How2Sign BiLSTM-CTC"

    if show_sli:
        if (split_filter in ("All documented splits", "Test") and metric_filter in ("All reported metrics", "Accuracy", "Error rate")
                and experiment_filter in ("All experiments", "SLI final test")):
            st.subheader("Isharah-500 · SLI Phone V1")
            st.caption("Final test · 40 samples · known-sentence constrained candidate decoding")
            left, right = st.columns(2, gap="large")
            with left:
                st.markdown("**Exact sentence accuracy** (higher is better)")
                compare((("Greedy", 50.0, False), ("Optimized", 67.5, True)))
            with right:
                st.markdown("**Gloss error rate** (lower is better)")
                compare((("Greedy", 31.52, False), ("Optimized", 26.67, True)))
            st.caption("Optimized decoding: 27 of 40 sentences correct. Candidate coverage 39/40. Mean processing time 24.86 s per sample.")
            st.warning("The candidate-constrained recognizer supports 490 known sentences. Results cover 40 final-test examples; upstream pretraining overlap is not fully verified. This is a research prototype, not real-time recognition.")
        if (split_filter in ("All documented splits", "Development / pilot", "Validation")
                and metric_filter in ("All reported metrics", "Accuracy", "Error rate")
                and experiment_filter in ("All experiments", "SLI development decoding")):
            st.subheader("Isharah-500 · SLI development experiments")
            if split_filter in ("All documented splits", "Development / pilot"):
                st.caption("21-sample pilot set; these development figures are separate from the 40-sample final test.")
                st.dataframe([
                    {"Experiment": "SLI greedy", "Samples": 21, "Exact match": "42.86%", "GER": "27.96%"},
                    {"Experiment": "Sentence correction", "Samples": 21, "Exact match": "66.67%", "GER": "22.58%"},
                    {"Experiment": "Exact CTC", "Samples": 21, "Exact match": "76.19%", "GER": "22.58%"},
                    {"Experiment": "Exact CTC + TTA", "Samples": 21, "Exact match": "80.95%", "GER": "17.20%"},
                ], hide_index=True, width="stretch")
            if split_filter in ("All documented splits", "Validation"):
                st.caption("Validation subset: 50 samples; distinct from the 21-sample development set and final test.")
                st.dataframe([{"Experiment": "SLI + CTC + TTA", "Samples": 50,
                               "Exact match": "70.00%", "GER": "25.00%"}], hide_index=True, width="stretch")
            st.caption("Evaluation subsets and feature-extraction methods differ; these rows are not a common benchmark.")
        if (show_isharah_baselines and split_filter in ("All documented splits", "Validation")
                and experiment_filter in ("All experiments", "Hand-centric SI baseline")
                and metric_filter in ("All reported metrics", "Error rate", "Accuracy", "Training loss")):
            st.subheader("Isharah-500 · hand-only SI baseline development")
            st.caption("500-sample signer-independent development split. Epoch-15 exact match is corrected from 0.28 to 0.07 by the canonical error analysis.")
            st.bar_chart([{"Experiment": "SI pilot · 5 ep", "GER": .8902},
                          {"Experiment": "Hand-centric · 5 ep", "GER": .8548},
                          {"Experiment": "Resume · 10 ep", "GER": .7722},
                          {"Experiment": "Resume · 15 ep corrected", "GER": .713467}],
                         x="Experiment", y="GER", color="#8b7cf6")
            st.caption("GER by development run. This is an experimental hand-only BiGRU-CTC track and is distinct from the SLI Phone V1 system above.")
            st.dataframe([
                {"Method": "Original weights", "Validation exact match": "48.00%", "GER": "32.55%"},
                {"Method": "Last two blocks + head, epoch 1", "Validation exact match": "44.00%", "GER": "34.91%"},
                {"Method": "Head only, epoch 1", "Validation exact match": "48.00%", "GER": "33.02%"},
            ], hide_index=True, width="stretch")
            st.caption("Fine-tuning did not improve validation results; original pretrained weights were retained.")

    if (show_isharah_baselines and split_filter == "All documented splits"
            and experiment_filter in ("All experiments", "Original BiGRU-CTC", "Double CoSign")
            and metric_filter in ("All reported metrics", "Accuracy", "Error rate")):
        st.subheader("Isharah-500 · original research comparisons")
        rows = []
        if experiment_filter in ("All experiments", "Original BiGRU-CTC"):
            rows.append({"Experiment": "Original BiGRU-CTC", "Samples": 2_000, "Exact match": "4.10%", "GER": "77.14%", "Context": "hand-only baseline"})
        if experiment_filter in ("All experiments", "Double CoSign"):
            rows.extend([
                {"Experiment": "Double CoSign · official keypoints", "Samples": 2_000, "Exact match": "69.65%", "GER": "18.09%", "Context": "official keypoints"},
                {"Experiment": "Double CoSign · extracted keypoints", "Samples": 21, "Exact match": "33.33%", "GER": "39.78%", "Context": "21-sample pilot"},
            ])
        st.dataframe(rows, hide_index=True, width="stretch")
        st.caption("This report does not specify one common protocol for all rows. Sample counts and input types stay visible; these are research provenance, not a common benchmark.")

    if (show_karsl and split_filter in ("All documented splits", "Test")
            and experiment_filter in ("All experiments", "KArSL frozen CNN")
            and metric_filter in ("All reported metrics", "Accuracy", "Top-5")):
        st.subheader("KArSL-502 · frozen CNN")
        st.caption("Restricted primary test subset · 24,536 examples · 500 true classes; model has 502 output classes")
        st.dataframe([{"Measure": "Forced-choice top-1 accuracy", "Result": "52.5187%"},
                      {"Measure": "Macro F1", "Result": "0.485208"},
                      {"Measure": "Top-5 accuracy", "Result": "74.2908%"},
                      {"Measure": "Accepted-prediction coverage", "Result": "0.00%"},
                      {"Measure": "Accepted accuracy", "Result": "Undefined; no accepted predictions"}],
                     hide_index=True, width="stretch")
        st.warning("Restricted test subset with historical test exposure and unresolved source-label / Pose provenance limits. The frozen policy marks every prediction uncertain; top-k outputs are unverified candidates.")

    if (show_wlasl and split_filter in ("All documented splits", "Test")
            and experiment_filter in ("All experiments", "WLASL Transformer")
            and metric_filter in ("All reported metrics", "Accuracy", "Top-5")):
        st.subheader("WLASL-2000 · Transformer evaluation")
        st.caption("Final test report · 1,650 clips · 1,331 represented classes · checkpoint epoch 60")
        wlasl_top1, wlasl_top5 = st.columns(2)
        wlasl_top1.metric("Top-1", "29.03%")
        wlasl_top5.metric("Top-5", "54.61%")
        st.info("The evaluation JSON is present, but this checkout does not include the WLASL model checkpoint. These are report figures, not a runnable engine here.")

    if (show_arabsign and split_filter in ("All documented splits", "Validation")
            and experiment_filter in ("All experiments", "ArabSign BiLSTM")):
        st.subheader("ArabSign · BiLSTM-CTC training report")
        st.caption("Validation set: 1,500 samples · five-epoch report · checkpoint absent in this checkout")
        if metric_filter in ("All reported metrics", "Training loss"):
            st.line_chart([{"Epoch": 1, "Train CTC loss": 5.2308, "Validation CTC loss": 3.9003},
                           {"Epoch": 2, "Train CTC loss": 3.9071, "Validation CTC loss": 3.8271},
                           {"Epoch": 3, "Train CTC loss": 3.8501, "Validation CTC loss": 3.8321},
                           {"Epoch": 4, "Train CTC loss": 3.8217, "Validation CTC loss": 3.7816},
                           {"Epoch": 5, "Train CTC loss": 3.8025, "Validation CTC loss": 3.7934}],
                          x="Epoch", y=["Train CTC loss", "Validation CTC loss"], color=["#3ee6e0", "#8b7cf6"])
        if metric_filter in ("All reported metrics", "Error rate", "Accuracy"):
            st.write("Reported validation WER: **84.93%** · token accuracy: **15.07%**. These metrics come from the project technical report.")

    if (show_how2sign and split_filter in ("All documented splits", "Validation")
            and experiment_filter in ("All experiments", "How2Sign pilot")):
        st.subheader("How2Sign · ASL BiLSTM-CTC pilot")
        st.caption("Pilot training: 2,000 train samples and 500 validation samples · checkpoint absent in this checkout")
        if metric_filter in ("All reported metrics", "Training loss"):
            st.line_chart([{"Epoch": 1, "Train CTC loss": 9.7094, "Validation CTC loss": 7.3555},
                           {"Epoch": 2, "Train CTC loss": 6.9982, "Validation CTC loss": 7.3669},
                           {"Epoch": 3, "Train CTC loss": 6.9119, "Validation CTC loss": 7.5407},
                           {"Epoch": 4, "Train CTC loss": 6.8240, "Validation CTC loss": 7.5599},
                           {"Epoch": 5, "Train CTC loss": 6.7265, "Validation CTC loss": 7.4038}],
                          x="Epoch", y=["Train CTC loss", "Validation CTC loss"], color=["#3ee6e0", "#8b7cf6"])
        if metric_filter in ("All reported metrics", "Error rate", "Accuracy"):
            st.write("Best logged pilot validation WER: **99.71%** (epoch 3) · token accuracy: **0.29%**. This small pilot does not support translation claims.")

    st.caption("Sources: isharah500/reports/FINAL_RESEARCH_RESULTS.md; isharah500/reports/experiment_comparison.md; karsl/ml/reports/evaluation_report_502.md; wlasl/ml/results2000/final_eval_test.json; ml/sign_language/reports/evaluation_report.md")


def render_about() -> None:
    title("Communication with context", "A graduation research project exploring computer vision and sequence modeling for sign language accessibility.")
    story((
        ("The problem", "Communication between signers and non-signers often depends on an interpreter being available."),
        ("The mission", "Make recognition research easier to understand and evaluate, keeping every sign language's identity, vocabulary and task visible."),
        ("Data engineering", "Five dataset tracks with quality, split and provenance reports."),
        ("Machine learning development", "Continuous recognition with CTC and recurrent models, and isolated-sign classifiers."),
        ("Research and experimentation", "On Isharah-500, an original BiGRU-CTC baseline, Double CoSign comparisons, hand-only runs and fine-tuning trials."),
        ("Model optimization", "Exact CTC decoding with temporal test-time augmentation for the Isharah-500 SLI pipeline."),
        ("Software engineering", "Model adapters, readiness checks and isolated Python runtimes."),
        ("Integration", "One Streamlit experience across all tracks. A model runs only when its assets are present."),
    ))
    st.warning("The current systems have research limitations and should not be treated as qualified interpreting tools.")
    st.subheader("Technology")
    st.write("Python · PyTorch · OpenCV · MediaPipe · ONNX Runtime · NumPy · Streamlit · CTC sequence decoding")
    st.subheader("Future improvement areas")
    for item in ("Evaluate on additional consented, independently recorded videos.",
                 "Expand vocabularies and validate open-set / unknown-sign behavior.",
                 "Review language labels, sample provenance and signer-disjoint protocols with domain experts.",
                 "Benchmark end-to-end runtime, accessibility and any text-generation component before deployment."):
        st.markdown(f"- {item}")
    st.subheader("Attribution and references")
    st.markdown("- [ArabSign dataset and benchmark](https://hamzah-luqman.github.io/ArabSign/) · Luqman et al., IEEE FG 2023\n- [How2Sign dataset](https://how2sign.github.io/) · Duarte et al., CVPR 2021\n- [KArSL dataset](https://hamzah-luqman.github.io/KArSL/) · Sidig et al., ACM TALLIP 2021\n- [WLASL research site](https://dxli94.github.io/WLASL/) · Li et al., WACV 2020\n- [Isharah CSLR dataset](https://snalyami.github.io/Isharah_CSLR/) · [SLI source model](https://huggingface.co/DF-Team/sli-sentences)\n- [SIGNOVA project repository](https://github.com/SIGNOVA-Team/SIGNOVA)")
    st.caption("Team member names and individual roles are omitted because verified attribution details are not available in this checkout. Review each source's license and access terms before redistributing data or model assets.")


def main() -> None:
    for key, value in (("page", "Home"), ("recognition_result", None), ("recognition_history", []),
                       ("result_note", ""), ("upload_nonce", 0), ("ui_language", "English"), ("appearance", "Dark")):
        if key not in st.session_state:
            st.session_state[key] = value
    apply_theme(light=st.session_state.appearance == "Light", rtl=is_arabic())
    logo_svg = (Path(__file__).parent / "assets" / "logo.svg").read_text(encoding="utf-8").strip()
    with st.sidebar:
        html_block(f'<div class="brand">{logo_svg}<div><b>SIGNOVA</b><span>{ui("From movement to meaning", "من الحركة إلى المعنى")}</span></div></div>')
        st.radio(ui("Pages", "الصفحات"), PAGES, key="page", label_visibility="collapsed",
                 format_func=lambda p: AR_NAV[p] if is_arabic() else p)
        st.selectbox("Language / اللغة", ["English", "العربية"], key="ui_language")
        st.selectbox(ui("Appearance", "المظهر"), ["Dark", "Light"], key="appearance")
        status = sum(1 for _, _, ok, _ in inventory() if ok)
        html_block(f'<span class="tag {"ready" if status else "missing"}">{status} {ui("inference engines ready", "محركات جاهزة")}</span>')
        st.caption("Research prototype. Uploaded files are processed temporarily and removed after inference.")
    dispatch = {"Home": render_home, "Recognition Studio": render_studio, "Model Hub": render_models,
                "Dataset Explorer": render_datasets, "Technology": render_technology,
                "Research & Evaluation": render_analytics, "About SIGNOVA": render_about}
    dispatch[st.session_state.page]()


if __name__ == "__main__":
    main()
