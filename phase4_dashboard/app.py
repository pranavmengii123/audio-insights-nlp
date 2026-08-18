"""
Phase 4: Streamlit dashboard for the Real-Time Multimodal Audio-to-Insights
Intelligence Pipeline.

Renders whatever Phase 1 (transcript), Phase 2 (ABSA), and Phase 3
(insights) have produced for a recording -- progressively, so it's useful
even before every phase has been run for a given file (see
`data_loader.py`'s module docstring).

Also lets you skip the notebooks entirely: the sidebar has a file uploader
that runs Phase 1 -> Phase 2 -> Phase 3 automatically on whatever audio file
you drop in, then selects it for viewing below. Each phase's model is loaded
once per running dashboard process (via st.cache_resource) and reused for
every subsequent upload, so only the first upload after starting the
dashboard pays the model-loading cost.

Run with (from the repo root, `audio_insights_nlp/`):
    streamlit run phase4_dashboard/app.py
"""

from __future__ import annotations

import sys
import traceback
from pathlib import Path

# So `import phase1_asr` / `phase2_absa` / `phase3_summary` / `phase4_dashboard`
# resolve regardless of the working directory Streamlit was launched from.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.append(str(_REPO_ROOT))

import streamlit as st

from phase4_dashboard.config import DashboardConfig
from phase4_dashboard.data_loader import (
    SENTIMENT_COLORS,
    discover_recordings,
    load_recording,
    segment_aspect_map,
)

CONFIG = DashboardConfig(output_dir=_REPO_ROOT / "output")
UPLOADS_DIR = _REPO_ROOT / "data" / "uploads"

# Keep in sync with phase1_asr.config.AudioConfig.supported_extensions
# (minus the leading dot -- st.file_uploader's `type` wants bare extensions).
SUPPORTED_UPLOAD_TYPES = ["wav", "mp3", "m4a", "flac", "ogg", "aac", "opus"]

st.set_page_config(page_title=CONFIG.page_title, page_icon=CONFIG.page_icon, layout="wide")


# ---------------------------------------------------------------------------
# Pipeline loading (cached so each model loads once per dashboard process,
# not once per uploaded file -- see module docstring / pipeline.py's note).
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner=False)
def _get_phase1_pipeline():
    from phase1_asr import AudioToTranscriptPipeline, PipelineConfig

    return AudioToTranscriptPipeline(PipelineConfig(output_dir=CONFIG.output_dir))


@st.cache_resource(show_spinner=False)
def _get_phase2_pipeline():
    from phase2_absa import ABSAPipeline, PipelineConfig

    return ABSAPipeline(PipelineConfig(output_dir=CONFIG.output_dir))


@st.cache_resource(show_spinner=False)
def _get_phase3_pipeline():
    from phase3_summary import InsightsPipeline, PipelineConfig

    return InsightsPipeline(PipelineConfig(output_dir=CONFIG.output_dir))


def _save_uploaded_file(uploaded_file) -> Path:
    """Persist a Streamlit UploadedFile to data/uploads/ and return its path."""
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    dest_path = UPLOADS_DIR / uploaded_file.name
    with open(dest_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    return dest_path


def _existing_outputs(stem: str) -> tuple[Path, Path, Path]:
    return (
        CONFIG.output_dir / f"{stem}_transcript.json",
        CONFIG.output_dir / f"{stem}_absa.json",
        CONFIG.output_dir / f"{stem}_insights.json",
    )


def _process_uploaded_audio(uploaded_file, status_box) -> str:
    """Save the upload, run all 3 phases end-to-end, return the resulting stem.

    Reuses cached results if this exact filename was already fully
    processed in a previous run (all three output JSONs already exist).
    """
    status_box.info(f"Saving '{uploaded_file.name}'...")
    dest_path = _save_uploaded_file(uploaded_file)

    transcript_out, absa_out, insights_out = _existing_outputs(dest_path.stem)
    if transcript_out.exists() and absa_out.exists() and insights_out.exists():
        status_box.success(f"'{dest_path.name}' was already processed -- showing cached results.")
        return dest_path.stem

    status_box.info(
        "Phase 1/3 -- transcribing audio (first run also loads the Whisper model, "
        "can take a while)..."
    )
    transcript_path = _get_phase1_pipeline().run_and_save(dest_path)

    status_box.info("Phase 2/3 -- detecting aspects & scoring sentiment...")
    absa_path = _get_phase2_pipeline().run_and_save(transcript_path)

    status_box.info("Phase 3/3 -- summarizing & building insights...")
    _get_phase3_pipeline().run_and_save(transcript_path, absa_path)

    status_box.success(f"Done! Loaded '{dest_path.name}'.")
    return dest_path.stem


def render_uploader() -> None:
    """Sidebar widget: drop an audio file in, the whole pipeline runs automatically."""
    st.sidebar.markdown("---")
    st.sidebar.subheader("Process a new recording")
    uploaded_file = st.sidebar.file_uploader(
        "Drop an audio file (wav / mp3 / m4a / flac / ogg / aac / opus)",
        type=SUPPORTED_UPLOAD_TYPES,
        help="Runs transcription, aspect sentiment, and summarization automatically -- "
        "no notebooks needed.",
    )
    if uploaded_file is None:
        return

    upload_key = f"{uploaded_file.name}:{uploaded_file.size}"
    processed_keys = st.session_state.setdefault("processed_upload_keys", set())

    if upload_key in processed_keys:
        st.sidebar.caption(f"'{uploaded_file.name}' already processed this session.")
        return

    status_box = st.sidebar.empty()
    try:
        new_stem = _process_uploaded_audio(uploaded_file, status_box)
        processed_keys.add(upload_key)
        st.session_state["newly_processed_stem"] = new_stem
    except Exception as exc:  # noqa: BLE001 -- surfacing any pipeline failure to the UI
        status_box.error(f"Processing '{uploaded_file.name}' failed: {exc}")
        with st.sidebar.expander("Error details"):
            st.code(traceback.format_exc())


def _badge(label: str, color: str | None = None) -> str:
    """Plain inline-HTML pill badge -- deliberately avoids Streamlit's
    newer `:color[text]` markdown syntax, which isn't available in every
    Streamlit version; raw HTML via unsafe_allow_html has worked since
    Streamlit's earliest releases."""
    color = color or SENTIMENT_COLORS.get(label.upper(), "#57606a")
    return (
        f"<span style='background:{color}22;color:{color};padding:3px 12px;"
        f"border-radius:12px;font-weight:600;font-size:0.85rem;white-space:nowrap'>{label}</span>"
    )


def render_header(bundle) -> None:
    t = bundle.transcript
    st.caption(
        f"{Path(t.audio_path).name}  ·  {t.audio_duration_sec:.1f}s  ·  "
        f"lang={t.detected_language} ({t.language_probability:.0%})  ·  "
        f"{len(t.segments)} segment(s)"
    )
    if bundle.insights:
        st.markdown(_badge(bundle.insights.overall_sentiment), unsafe_allow_html=True)


def render_summary(insights) -> None:
    st.subheader("Executive Summary")
    st.write(insights.executive_summary)
    st.caption(f"Model: {insights.summarization_model}  ·  processed in {insights.processing_time_sec:.2f}s")


def render_aspect_highlights(highlights) -> None:
    st.subheader("Aspect Highlights")
    if not highlights:
        st.info("No aspects detected in this recording.")
        return
    cols = st.columns(min(4, len(highlights)))
    for i, h in enumerate(highlights):
        with cols[i % len(cols)]:
            st.markdown(_badge(h.sentiment_label), unsafe_allow_html=True)
            st.metric(
                h.aspect.replace("_", " ").title(),
                f"{h.mention_count} mention(s)",
                f"{h.net_polarity:+.2f} net",
            )
            if h.example_quote:
                st.caption(f'"{h.example_quote}"')


def render_action_items(items) -> None:
    st.subheader("Action Items")
    if not items:
        st.success("No action items -- nothing flagged negative.")
        return
    for item in items:
        st.warning(item)


def render_raw_absa(absa) -> None:
    st.warning(
        "Phase 3 hasn't run for this recording yet -- showing the raw Phase 2 "
        "aspect summary. Run `phase3_demo.ipynb` for an executive summary and action items."
    )
    cols = st.columns(min(4, max(1, len(absa.aspect_summary))))
    for i, (aspect, s) in enumerate(absa.aspect_summary.items()):
        with cols[i % len(cols)]:
            st.metric(aspect.replace("_", " ").title(), f"{s.mention_count} mention(s)", f"{s.net_polarity:+.2f} net")


def render_transcript(transcript, aspect_map) -> None:
    st.subheader("Transcript")
    for seg in transcript.segments:
        mentions = aspect_map.get(seg.id, [])
        flag = " ⚠️" if seg.is_low_confidence else ""
        st.markdown(f"**[{seg.start:6.2f}–{seg.end:6.2f}]{flag}** {seg.text}")
        if mentions:
            chips = "&nbsp;&nbsp;".join(_badge(m.aspect, SENTIMENT_COLORS.get(m.sentiment_label.upper())) for m in mentions)
            st.markdown(chips, unsafe_allow_html=True)


def main() -> None:
    st.sidebar.title(f"{CONFIG.page_icon} {CONFIG.page_title}")
    render_uploader()

    stems = discover_recordings(CONFIG.output_dir)
    if not stems:
        st.title(f"{CONFIG.page_icon} {CONFIG.page_title}")
        st.info(
            "No processed recordings yet. Use the uploader in the sidebar to add an "
            "audio file -- transcription, aspect sentiment, and summarization all run "
            "automatically, and results will appear here."
        )
        return

    # If we just finished processing an upload this run, default the picker to it
    # instead of relying purely on mtime ordering from discover_recordings().
    default_index = 0
    newly_processed_stem = st.session_state.get("newly_processed_stem")
    if newly_processed_stem in stems:
        default_index = stems.index(newly_processed_stem)

    # Streamlit reruns this whole script top-to-bottom on every widget
    # interaction, so `selected_stem` below already reflects the user's
    # latest choice -- no manual rerun/session_state bookkeeping needed.
    selected_stem = st.sidebar.selectbox("Recording", stems, index=default_index)
    bundle = load_recording(selected_stem, CONFIG.output_dir)

    st.sidebar.markdown(f"**Pipeline progress:** {bundle.phases_complete}/3 phases")
    st.sidebar.markdown("- Phase 1 (ASR): ✅ done")
    st.sidebar.markdown(f"- Phase 2 (ABSA): {'✅ done' if bundle.absa else '⬜ not run yet'}")
    st.sidebar.markdown(f"- Phase 3 (Insights): {'✅ done' if bundle.insights else '⬜ not run yet'}")

    st.title(f"{CONFIG.page_icon} {bundle.stem.replace('_', ' ').title()}")
    render_header(bundle)

    if bundle.insights:
        render_summary(bundle.insights)
        render_aspect_highlights(bundle.insights.aspect_highlights)
        render_action_items(bundle.insights.action_items)
    elif bundle.absa:
        render_raw_absa(bundle.absa)
    else:
        st.warning(
            "Phase 2 hasn't run for this recording yet -- showing transcript only. "
            "Run `phase2_demo.ipynb` for aspect sentiment."
        )

    aspect_map = segment_aspect_map(bundle.absa) if bundle.absa else {}
    render_transcript(bundle.transcript, aspect_map)


if __name__ == "__main__":
    main()
