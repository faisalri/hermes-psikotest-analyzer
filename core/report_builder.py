from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import List, Tuple

from config.settings import OUTPUTS_DIR
from core.review_bot import ReviewBotResult
from core.segment_detector import SubtestSegment
from core.solver_evaluator import QuestionEvaluation
from core.vision_extractor import load_prompt
from utils.ollama_client import generate_chat


def generate_coaching_summary(
    segments: List[SubtestSegment],
    evaluations: List[QuestionEvaluation],
    reviews: List[ReviewBotResult],
    reasoning_model: str,
    keep_alive: str = "2m",
) -> str:
    coach_prompt = load_prompt("summary_and_refs.txt")

    subtest_lines = [
        f"- {s.subtest_title}: {s.detected_question_count} questions, duration {s.duration_str} "
        f"(avg {s.avg_seconds_per_question}s/question)"
        for s in segments
    ] or ["- No distinct subtest segments isolated."]

    eval_lines = []
    for ev, rev in zip(evaluations, reviews):
        eval_lines.append(
            f"- [{ev.timestamp_str}] {ev.subtest_title} | Q#{ev.question_number} ({ev.question_type}) | "
            f"User: {ev.user_selected_answer} vs AI: {ev.proposed_answer} -> {ev.alignment_status} | "
            f"ReviewBot: {rev.verdict} ({rev.confidence})"
        )

    prompt = (
        f"{coach_prompt}\n\n"
        "=== DETECTED SUBTESTS ===\n"
        + "\n".join(subtest_lines)
        + "\n\n=== QUESTION-BY-QUESTION RESULTS ===\n"
        + ("\n".join(eval_lines) if eval_lines else "No questions evaluated.")
    )

    return generate_chat(
        model=reasoning_model,
        prompt=prompt,
        keep_alive=keep_alive,
        temperature=0.3,
    )


def build_reports(
    video_name: str,
    video_meta: dict,
    segments: List[SubtestSegment],
    evaluations: List[QuestionEvaluation],
    reviews: List[ReviewBotResult],
    coaching_notes: str,
) -> Tuple[str, str]:
    """
    Returns (quick_preview_md, full_summary_md).
    """
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    total_q = len(evaluations)
    matches = sum(1 for e in evaluations if e.alignment_status == "MATCH")
    mismatches = sum(1 for e in evaluations if e.alignment_status == "MISMATCH")
    unclear = sum(1 for e in evaluations if e.alignment_status == "UNCLEAR_INPUT")
    flagged = sum(1 for r in reviews if r.verdict == "FLAG_FOR_REVIEW")

    # 1. QUICK PREVIEW
    preview_lines = [
        f"# Quick Preview — {video_name}",
        f"- **Generated At:** {generated_at}",
        f"- **Video Duration:** {video_meta.get('duration_str', 'Unknown')} ({video_meta.get('width')}x{video_meta.get('height')})",
        f"- **Detected Subtests:** {len(segments)}",
        f"- **Evaluated Questions:** {total_q} (`MATCH`: {matches} | `MISMATCH`: {mismatches} | `UNCLEAR`: {unclear})",
        f"- **Review Bot Flags:** {flagged} item(s) marked `FLAG_FOR_REVIEW`",
        "",
        "## Subtest Breakdown",
    ]

    if segments:
        preview_lines.append("| # | Subtest Title | Window | Questions | Duration | Avg Pace |")
        preview_lines.append("| :--- | :--- | :--- | :---: | :---: | :---: |")
        for seg in segments:
            from core.video_processor import format_timestamp
            win = f"{format_timestamp(seg.start_sec)} - {format_timestamp(seg.end_sec)}"
            preview_lines.append(
                f"| {seg.segment_id} | {seg.subtest_title} | {win} | "
                f"{seg.detected_question_count} | {seg.duration_str} | {seg.avg_seconds_per_question}s/q |"
            )
    else:
        preview_lines.append("- No active test/subtest segments detected.")

    preview_lines.extend(
        [
            "",
            "## Key Takeaways & Study Focus",
            coaching_notes,
        ]
    )
    quick_preview_md = "\n".join(preview_lines)

    # 2. FULL SUMMARY
    full_lines = [
        f"# Full Evaluation Summary — {video_name}",
        f"- **Generated At:** {generated_at}",
        f"- **Source Recording:** `{video_name}` (Duration: {video_meta.get('duration_str', 'Unknown')})",
        f"- **Summary Stats:** Total Evaluated = {total_q} | Match = {matches} | Mismatch = {mismatches} | Unclear = {unclear} | Review Bot Flagged = {flagged}",
        "",
        "---",
        "",
        "## 1. Subtest Overview",
    ]

    for seg in segments:
        full_lines.append(
            f"- **{seg.subtest_title}**: {seg.detected_question_count} questions | "
            f"Duration: `{seg.duration_str}` | Pace: `{seg.avg_seconds_per_question}s/question`"
        )

    full_lines.extend(
        [
            "",
            "---",
            "",
            "## 2. Coaching, Weaknesses & Web Study References",
            coaching_notes,
            "",
            "---",
            "",
            "## 3. Question-by-Question Breakdown & Review Bot Audit",
        ]
    )

    for idx, (ev, rev) in enumerate(zip(evaluations, reviews), start=1):
        full_lines.extend(
            [
                f"### Item {idx} — [{ev.timestamp_str}] {ev.subtest_title} (Q#{ev.question_number})",
                f"- **Question Type:** `{ev.question_type}`",
                f"- **Visual Clarity:** `{ev.visual_clarity}`",
                f"- **User Selected (Video):** `{ev.user_selected_answer}`",
                f"- **Hermes Proposed Answer:** `{ev.proposed_answer}`",
                f"- **Alignment:** **{ev.alignment_status}**",
                f"- **Review Bot Verdict:** `{rev.verdict}` (Confidence: `{rev.confidence}`)",
                f"- **Review Bot Notes:** {rev.issues_found}",
                "",
                "**Extracted Prompt / Visual Cue:**",
                f"> {ev.question_content}",
                "",
                "**Step-by-Step Analysis & Gap Diagnosis:**",
                ev.reasoning_and_diagnosis,
                "",
                "---",
            ]
        )

    full_summary_md = "\n".join(full_lines)
    return quick_preview_md, full_summary_md


def save_reports_locally(
    video_stem: str,
    quick_preview_md: str,
    full_summary_md: str,
) -> dict[str, Path]:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_stem = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in video_stem)

    preview_md_path = OUTPUTS_DIR / f"{safe_stem}_{stamp}_preview.md"
    preview_txt_path = OUTPUTS_DIR / f"{safe_stem}_{stamp}_preview.txt"
    full_md_path = OUTPUTS_DIR / f"{safe_stem}_{stamp}_full_summary.md"
    full_txt_path = OUTPUTS_DIR / f"{safe_stem}_{stamp}_full_summary.txt"

    preview_md_path.write_text(quick_preview_md, encoding="utf-8")
    preview_txt_path.write_text(quick_preview_md, encoding="utf-8")
    full_md_path.write_text(full_summary_md, encoding="utf-8")
    full_txt_path.write_text(full_summary_md, encoding="utf-8")

    return {
        "preview_md": preview_md_path,
        "preview_txt": preview_txt_path,
        "full_md": full_md_path,
        "full_txt": full_txt_path,
    }