from __future__ import annotations

import os
import shutil
import tempfile
import time
from pathlib import Path
from typing import List, Tuple

import streamlit as st

from config.settings import (
    DEFAULT_CROP_BOX,
    DEFAULT_REASONING_MODEL,
    DEFAULT_VISION_MODEL,
    DIFF_THRESHOLD,
    FALLBACK_REASONING_MODEL,
    MAX_KEYFRAMES,
    OLLAMA_BASE_URL,
    OUTPUTS_DIR,
    SAMPLE_FPS,
    TEMP_FRAMES_DIR,
)
from core.feedback_memory import load_all_corrections, save_correction
from core.report_builder import (
    build_reports,
    generate_coaching_summary,
    save_reports_locally,
)
from core.review_bot import ReviewBotResult, audit_evaluation_with_review_bot
from core.segment_detector import SubtestSegment, build_subtest_segments
from core.solver_evaluator import QuestionEvaluation, evaluate_question_with_hermes
from core.video_processor import (
    ExtractedFrame,
    extract_keyframes,
    extract_preview_frame,
    get_video_metadata,
)
from core.vision_extractor import VisionExtraction, analyze_frame_with_vision
from utils.ollama_client import check_ollama_health


# ==============================================================================
# 1. STREAMLIT & PIPELINE CONFIGURATIONS (EDIT HERE TO CUSTOMIZE DEFAULTS)
# ==============================================================================

# Page title, icon, and layout ("wide" gives more room for video/crop preview)
PAGE_TITLE: str = "Hermes Psikotest Analyzer"
PAGE_ICON: str = "🎯"
PAGE_LAYOUT: str = "wide"

# Creator note displayed at the bottom of the app (edit name, note, or links as needed)
CREATOR_NAME: str = "Faisal Riyadi"
CREATOR_NOTE: str = (
    "Built locally by Faisal Riyadi as a personal self-learning & evaluation tool "
    "to review speed, accuracy, and question patterns."
)
CREATOR_MOTTO: str = "Consistency is key; keep learning, keep growing until you master it!"

# Social / profile links shown in the footer (update URLs here anytime)
CREATOR_GITHUB_URL: str = "https://github.com/faisalri/"
CREATOR_LINKEDIN_URL: str = "https://www.linkedin.com/in/faisal-riyadi/"

# Preset model lists (automatically merged with models detected from Ollama)
# Add larger models here when running on stronger GPUs/VRAM in the future
VISION_MODEL_PRESETS: List[str] = [
    DEFAULT_VISION_MODEL,
    "qwen2.5vl:7b",
    "minicpm-v",
    "llava:7b",
]
REASONING_MODEL_PRESETS: List[str] = [
    DEFAULT_REASONING_MODEL,
    FALLBACK_REASONING_MODEL,
    "llama3.2",
    "qwen2.5",
    "mistral",
]

# Ollama keep-alive duration ("0" unloads immediately; "2m" keeps model warm briefly)
DEFAULT_KEEP_ALIVE: str = "2m"

# Default sampling & change detection settings
UI_DEFAULT_SAMPLE_FPS: float = SAMPLE_FPS
UI_DEFAULT_DIFF_THRESHOLD: float = DIFF_THRESHOLD
UI_DEFAULT_MAX_KEYFRAMES: int = MAX_KEYFRAMES

# Default normalized crop box: (x_min, y_min, x_max, y_max) in range [0.0, 1.0]
UI_DEFAULT_CROP_BOX: Tuple[float, float, float, float] = DEFAULT_CROP_BOX

# Supported video extensions for local upload
ALLOWED_VIDEO_TYPES: List[str] = ["mp4", "mkv", "avi", "mov", "webm"]


# ==============================================================================
# 2. HELPER FUNCTIONS
# ==============================================================================

def format_elapsed_time(seconds: float) -> str:
    """Formats elapsed duration into seconds, minutes, or hours."""
    total_sec = max(0, int(round(seconds)))
    if total_sec < 60:
        return f"{seconds:.1f}s"

    hours, rem = divmod(total_sec, 3600)
    minutes, secs = divmod(rem, 60)

    if hours > 0:
        return f"{hours}h {minutes}m {secs}s"
    return f"{minutes}m {secs}s"


def _cleanup_local_temp_files(video_path_str: str | None) -> None:
    """Removes temporary uploaded video directory and contents of temp_frames/."""
    if video_path_str:
        vid_path = Path(video_path_str)
        temp_parent = vid_path.parent
        if temp_parent.exists() and temp_parent.name.startswith("hermes_video_"):
            shutil.rmtree(temp_parent, ignore_errors=True)

    if TEMP_FRAMES_DIR.exists():
        for child in TEMP_FRAMES_DIR.iterdir():
            try:
                if child.is_dir():
                    shutil.rmtree(child, ignore_errors=True)
                else:
                    child.unlink(missing_ok=True)
            except OSError:
                continue


def _init_session_state() -> None:
    if "analysis_bundle" not in st.session_state:
        st.session_state["analysis_bundle"] = None
    if "saved_video_path" not in st.session_state:
        st.session_state["saved_video_path"] = None
    if "saved_video_name" not in st.session_state:
        st.session_state["saved_video_name"] = None


def _clear_completed_run() -> None:
    """Clears completed results, progress bar, temp video, and temp_frames/."""
    saved_vid = st.session_state.get("saved_video_path")
    _cleanup_local_temp_files(saved_vid)

    st.session_state["analysis_bundle"] = None
    st.session_state["saved_video_path"] = None
    st.session_state["saved_video_name"] = None

    progress_slot = st.session_state.pop("progress_slot", None)
    if progress_slot is not None:
        progress_slot.empty()


def _build_model_options(installed_models: List[str], presets: List[str], preferred: str) -> List[str]:
    """Combines auto-detected Ollama models with presets while preserving order."""
    ordered: List[str] = []
    for m in [preferred] + installed_models + presets:
        if m and m not in ordered:
            ordered.append(m)
    return ordered


def _persist_uploaded_video(uploaded_file) -> Path:
    temp_dir = Path(tempfile.mkdtemp(prefix="hermes_video_"))
    suffix = Path(uploaded_file.name).suffix or ".mp4"
    target_path = temp_dir / f"input_recording{suffix}"
    with open(target_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    return target_path


def _run_full_pipeline(
    video_path: Path,
    video_name: str,
    vision_model: str,
    reasoning_model: str,
    sample_fps: float,
    diff_threshold: float,
    max_keyframes: int,
    crop_box: Tuple[float, float, float, float],
    keep_alive: str,
    use_past_corrections: bool,
) -> dict:
    started_at = time.perf_counter()
    meta = get_video_metadata(video_path)
    run_frames_dir = TEMP_FRAMES_DIR / f"run_{os.getpid()}_{Path(video_name).stem}"
    run_frames_dir.mkdir(parents=True, exist_ok=True)

    # Store progress container in session_state so Clear can remove it cleanly
    progress_slot = st.session_state.get("progress_slot") or st.empty()
    st.session_state["progress_slot"] = progress_slot
    prog_bar = progress_slot.progress(0.0, text="Step 1/4: Extracting key frames from local video...")

    def on_frame_progress(frac: float, msg: str) -> None:
        prog_bar.progress(min(0.25, frac * 0.25), text=f"Step 1/4: {msg}")

    keyframes: List[ExtractedFrame] = extract_keyframes(
        video_path=video_path,
        output_dir=run_frames_dir,
        sample_fps=sample_fps,
        diff_threshold=diff_threshold,
        max_keyframes=max_keyframes,
        crop_box=crop_box,
        progress_callback=on_frame_progress,
    )

    extractions: List[VisionExtraction] = []
    total_kf = max(1, len(keyframes))
    for i, kf in enumerate(keyframes, start=1):
        pct = 0.25 + (i / total_kf) * 0.30
        prog_bar.progress(
            min(0.55, pct),
            text=f"Step 2/4: Vision reading frame {i}/{len(keyframes)} ({kf.timestamp_str})...",
        )
        ext = analyze_frame_with_vision(
            frame_index=kf.index,
            timestamp_sec=kf.timestamp_sec,
            timestamp_str=kf.timestamp_str,
            image_path=kf.cropped_image_path,
            vision_model=vision_model,
            keep_alive=keep_alive,
        )
        extractions.append(ext)

    prog_bar.progress(0.58, text="Step 3/4: Detecting subtest segments & solving questions...")
    segments: List[SubtestSegment] = build_subtest_segments(extractions)
    target_items: List[VisionExtraction] = (
        [item for seg in segments for item in seg.items]
        if segments
        else extractions
    )

    evaluations: List[QuestionEvaluation] = []
    reviews: List[ReviewBotResult] = []
    total_items = max(1, len(target_items))

    for idx, item in enumerate(target_items, start=1):
        pct = 0.58 + (idx / total_items) * 0.32
        prog_bar.progress(
            min(0.90, pct),
            text=f"Step 3/4: Hermes solving & Review Bot auditing item {idx}/{len(target_items)}...",
        )
        ev = evaluate_question_with_hermes(
            extraction=item,
            reasoning_model=reasoning_model,
            use_past_corrections=use_past_corrections,
            keep_alive=keep_alive,
        )
        rev = audit_evaluation_with_review_bot(
            evaluation=ev,
            reasoning_model=reasoning_model,
            keep_alive=keep_alive,
        )
        evaluations.append(ev)
        reviews.append(rev)

    prog_bar.progress(0.93, text="Step 4/4: Generating coaching summary & saving reports...")
    coaching_notes = generate_coaching_summary(
        segments=segments,
        evaluations=evaluations,
        reviews=reviews,
        reasoning_model=reasoning_model,
        keep_alive=keep_alive,
    )

    elapsed_seconds = round(time.perf_counter() - started_at, 2)
    elapsed_formatted = format_elapsed_time(elapsed_seconds)

    quick_preview_md, full_summary_md = build_reports(
        video_name=video_name,
        video_meta=meta,
        segments=segments,
        evaluations=evaluations,
        reviews=reviews,
        coaching_notes=coaching_notes,
        elapsed_seconds=elapsed_seconds,
    )

    saved_paths = save_reports_locally(
        video_stem=Path(video_name).stem,
        quick_preview_md=quick_preview_md,
        full_summary_md=full_summary_md,
    )

    prog_bar.progress(1.0, text=f"Completed in {elapsed_formatted}.")
    return {
        "meta": meta,
        "elapsed_seconds": elapsed_seconds,
        "keyframes": keyframes,
        "extractions": extractions,
        "segments": segments,
        "evaluations": evaluations,
        "reviews": reviews,
        "coaching_notes": coaching_notes,
        "quick_preview_md": quick_preview_md,
        "full_summary_md": full_summary_md,
        "saved_paths": saved_paths,
    }


# ==============================================================================
# 3. MAIN STREAMLIT APP
# ==============================================================================

def main() -> None:
    st.set_page_config(
        page_title=PAGE_TITLE,
        page_icon=PAGE_ICON,
        layout=PAGE_LAYOUT,
    )
    _init_session_state()

    st.title(f"{PAGE_ICON} {PAGE_TITLE}")
    st.caption(
        "Local screen-recording evaluator powered by Vision + Hermes 3 + Review Bot "
        "— outputs saved locally as .md and .txt."
    )

    ollama_ok, installed_models = check_ollama_health(OLLAMA_BASE_URL)

    # --- Sidebar: Auto-Detected Model Dropdowns & Pipeline Settings ---
    with st.sidebar:
        st.header("Model & Pipeline Settings")

        if st.button("Refresh Ollama Models", use_container_width=True):
            st.rerun()

        if ollama_ok:
            st.success(f"Ollama online ({len(installed_models)} model(s) auto-detected)")
        else:
            st.error("Ollama not reachable at localhost:11434. Start Ollama first.")

        vision_options = _build_model_options(
            installed_models=installed_models,
            presets=VISION_MODEL_PRESETS,
            preferred=DEFAULT_VISION_MODEL,
        )
        reasoning_options = _build_model_options(
            installed_models=installed_models,
            presets=REASONING_MODEL_PRESETS,
            preferred=DEFAULT_REASONING_MODEL,
        )

        # Dropdown for Vision Model (auto-detects local Ollama models + presets)
        vision_model = st.selectbox(
            "Vision Model",
            options=vision_options,
            index=0,
            help="Auto-populated from Ollama + presets. Switch to larger/other models if you have more VRAM.",
        )

        # Dropdown for Reasoning/Solver/Evaluator Model (Hermes family default)
        reasoning_model = st.selectbox(
            "Reasoning & Evaluator Model",
            options=reasoning_options,
            index=0,
            help="Auto-populated from Ollama + presets. Switch to hermes3:3b or larger models as needed.",
        )

        # Keep-alive duration in Ollama ("0" frees memory right after call; "2m" keeps warm briefly)
        keep_alive = st.selectbox(
            "Ollama Keep-Alive",
            options=["0", "2m", "5m", "10m"],
            index=1,
            help="Controls how long Ollama keeps a loaded model in VRAM/RAM after a request.",
        )

        st.divider()
        st.subheader("Frame Extraction & ROI Crop")

        sample_fps = st.slider(
            "Sample FPS",
            min_value=0.2,
            max_value=2.0,
            value=float(UI_DEFAULT_SAMPLE_FPS),
            step=0.1,
        )
        diff_threshold = st.slider(
            "Screen Change Threshold",
            min_value=5.0,
            max_value=60.0,
            value=float(UI_DEFAULT_DIFF_THRESHOLD),
            step=1.0,
        )
        max_keyframes = st.slider(
            "Max Key Frames",
            min_value=10,
            max_value=300,
            value=int(UI_DEFAULT_MAX_KEYFRAMES),
            step=10,
        )

        st.caption("Normalized Crop Box (0.0 to 1.0 of frame width/height)")
        x_min = st.slider("Crop X Min (Left)", 0.0, 0.9, float(UI_DEFAULT_CROP_BOX[0]), 0.05)
        x_max = st.slider("Crop X Max (Right)", 0.1, 1.0, float(UI_DEFAULT_CROP_BOX[2]), 0.05)
        y_min = st.slider("Crop Y Min (Top)", 0.0, 0.9, float(UI_DEFAULT_CROP_BOX[1]), 0.05)
        y_max = st.slider("Crop Y Max (Bottom)", 0.1, 1.0, float(UI_DEFAULT_CROP_BOX[3]), 0.05)

        if x_max <= x_min:
            x_max = min(1.0, x_min + 0.1)
        if y_max <= y_min:
            y_max = min(1.0, y_min + 0.1)
        crop_box = (x_min, y_min, x_max, y_max)

        use_past_corrections = st.checkbox(
            "Inject Past Local Corrections",
            value=True,
            help="Uses saved entries from data/corrections.jsonl to guide future runs.",
        )

    # --- Main Area: Video Upload & Crop Preview ---
    uploaded_file = st.file_uploader(
        "Upload Full Psychotest Screen Recording (Local Only)",
        type=ALLOWED_VIDEO_TYPES,
        help="No manual trimming needed. Raw videos are processed locally and ignored by Git.",
    )

    if uploaded_file is not None:
        if st.session_state["saved_video_name"] != uploaded_file.name:
            persisted = _persist_uploaded_video(uploaded_file)
            st.session_state["saved_video_path"] = str(persisted)
            st.session_state["saved_video_name"] = uploaded_file.name
            st.session_state["analysis_bundle"] = None

        video_path = Path(st.session_state["saved_video_path"])
        meta = get_video_metadata(video_path)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Duration", meta["duration_str"])
        c2.metric("Resolution", f"{meta['width']}x{meta['height']}")
        c3.metric("FPS", meta["fps"])
        c4.metric("Total Frames", meta["frame_count"])

        with st.expander("Preview Crop Area Before Running", expanded=True):
            preview_sec = st.slider(
                "Preview Timestamp (seconds)",
                min_value=0.0,
                max_value=max(0.0, float(meta["duration_sec"])),
                value=min(15.0, float(meta["duration_sec"])),
                step=1.0,
            )
            col_full, col_crop = st.columns(2)
            full_img = extract_preview_frame(video_path, at_second=preview_sec, crop_box=None)
            crop_img = extract_preview_frame(video_path, at_second=preview_sec, crop_box=crop_box)
            with col_full:
                st.caption("Full Frame")
                if full_img is not None:
                    st.image(full_img, use_container_width=True)
            with col_crop:
                st.caption("Cropped Question ROI")
                if crop_img is not None:
                    st.image(crop_img, use_container_width=True)

        has_completed_run = st.session_state.get("analysis_bundle") is not None

        # Place Clear beside Run only after a run has completed so user can quickly reset after saving
        if has_completed_run:
            btn_run_col, btn_clear_col, _ = st.columns([1.2, 1.2, 5.6])
            run_btn = btn_run_col.button(
                "Run",
                type="primary",
                disabled=not ollama_ok,
                use_container_width=True,
            )
            clear_btn = btn_clear_col.button(
                "Clear",
                use_container_width=True,
                help="Clear completed results, temp video, and temp_frames/ after saving outputs.",
            )
            if clear_btn:
                _clear_completed_run()
                st.rerun()
        else:
            btn_run_col, _ = st.columns([1.2, 6.8])
            run_btn = btn_run_col.button(
                "Run",
                type="primary",
                disabled=not ollama_ok,
                use_container_width=True,
            )

        if run_btn:
            with st.spinner("Running local Vision + Hermes + Review Bot pipeline..."):
                bundle = _run_full_pipeline(
                    video_path=video_path,
                    video_name=uploaded_file.name,
                    vision_model=vision_model,
                    reasoning_model=reasoning_model,
                    sample_fps=sample_fps,
                    diff_threshold=diff_threshold,
                    max_keyframes=max_keyframes,
                    crop_box=crop_box,
                    keep_alive=keep_alive,
                    use_past_corrections=use_past_corrections,
                )
                st.session_state["analysis_bundle"] = bundle
                st.rerun()

    # --- Results Tabs ---
    bundle = st.session_state.get("analysis_bundle")
    if bundle is not None:
        st.divider()
        st.metric(
            "Generation Time",
            format_elapsed_time(float(bundle.get("elapsed_seconds", 0.0))),
        )

        tab_preview, tab_full, tab_feedback = st.tabs(
            [
                "Quick Preview",
                "Full Summary (.md / .txt)",
                "Correction Log (Self-Improve)",
            ]
        )

        saved_paths = bundle["saved_paths"]

        with tab_preview:
            st.markdown(bundle["quick_preview_md"])
            st.info(f"Saved locally to: `{OUTPUTS_DIR}`")
            d1, d2 = st.columns(2)
            d1.download_button(
                "Download Quick Preview (.md)",
                data=bundle["quick_preview_md"],
                file_name=saved_paths["preview_md"].name,
                mime="text/markdown",
            )
            d2.download_button(
                "Download Quick Preview (.txt)",
                data=bundle["quick_preview_md"],
                file_name=saved_paths["preview_txt"].name,
                mime="text/plain",
            )

        with tab_full:
            st.markdown(bundle["full_summary_md"])
            f1, f2 = st.columns(2)
            f1.download_button(
                "Download Full Summary (.md)",
                data=bundle["full_summary_md"],
                file_name=saved_paths["full_md"].name,
                mime="text/markdown",
            )
            f2.download_button(
                "Download Full Summary (.txt)",
                data=bundle["full_summary_md"],
                file_name=saved_paths["full_txt"].name,
                mime="text/plain",
            )

        with tab_feedback:
            st.subheader("Save Manual Correction")
            st.caption(
                "Record corrections when Vision or Hermes misreads a frame or misses a pattern rule. "
                "Stored locally in data/corrections.jsonl (gitignored)."
            )
            with st.form("correction_form"):
                fb_subtest = st.text_input("Subtest Title", value="General Subtest")
                fb_qtype = st.text_input("Question Type", value="visual_sequence")
                fb_snippet = st.text_area("Question / Pattern Snippet")
                fb_ai_ans = st.text_input("AI Proposed Answer")
                fb_true_ans = st.text_input("Verified / Corrected Answer")
                fb_note = st.text_area("Lesson Learned / Rule to Remember")
                submitted = st.form_submit_button("Save Local Correction")

                if submitted and fb_true_ans.strip():
                    save_correction(
                        subtest_title=fb_subtest,
                        question_type=fb_qtype,
                        question_snippet=fb_snippet,
                        ai_proposed_answer=fb_ai_ans,
                        corrected_answer=fb_true_ans,
                        user_note=fb_note,
                    )
                    st.success("Correction saved locally to data/corrections.jsonl.")

            past_records = load_all_corrections()
            st.caption(f"Total saved local corrections: {len(past_records)}")

    # --- Creator Note Footer ---
    st.divider()
    st.markdown(f"**Developed by:** {CREATOR_NAME}")

    github_svg = """
    <svg height="16" width="16" viewBox="0 0 16 16" fill="currentColor" style="vertical-align: -2px; margin-right: 5px;">
      <path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38
      0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52
      -.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2
      -3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82
      .64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08
      2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01
      1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0016 8c0-4.42-3.58-8-8-8z"/>
    </svg>
    """

    linkedin_svg = """
    <svg height="16" width="16" viewBox="0 0 24 24" fill="#0A66C2" style="vertical-align: -2px; margin-right: 5px;">
      <path d="M19 3A2 2 0 0 1 21 5V19A2 2 0 0 1 19 21H5A2 2 0 0 1 3 19V5A2 2 0 0 1 5
      3H19M18.5 18.5V13.2A3.26 3.26 0 0 0 15.24 9.94C14.39 9.94 13.4 10.46 12.92 11.24V10.13H10.13V18.5H12.92V13.57C12.92
      12.8 13.54 12.17 14.31 12.17A1.4 1.4 0 0 1 15.71 13.57V18.5H18.5M6.88 8.56A1.68 1.68 0 0 0 8.56
      6.88C8.56 5.95 7.81 5.19 6.88 5.19A1.69 1.69 0 0 0 5.19 6.88C5.19 7.81 5.95 8.56 6.88
      8.56M8.27 18.5V10.13H5.5V18.5H8.27Z"/>
    </svg>
    """

    st.markdown(
        f"""
        <div style="display: flex; gap: 18px; align-items: center; margin: 4px 0 8px 0;">
          <a href="{CREATOR_GITHUB_URL}" target="_blank" style="text-decoration: none; color: inherit; font-size: 0.9rem;">
            {github_svg}<span>GitHub (@faisalri)</span>
          </a>
          <a href="{CREATOR_LINKEDIN_URL}" target="_blank" style="text-decoration: none; color: inherit; font-size: 0.9rem;">
            {linkedin_svg}<span>LinkedIn ({CREATOR_NAME})</span>
          </a>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.caption(CREATOR_NOTE)
    st.markdown(f'> *"{CREATOR_MOTTO}"*')


if __name__ == "__main__":
    main()