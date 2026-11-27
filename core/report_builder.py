from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path
from typing import List, Tuple

from config.settings import OUTPUTS_DIR
from core.review_bot import ReviewBotResult
from core.segment_detector import SubtestSegment
from core.solver_evaluator import QuestionEvaluation
from core.vision_extractor import load_prompt
from utils.ollama_client import generate_chat


def _clean_text(text: str) -> str:
    """Removes leaked prompt placeholder tags or raw markdown fences."""
    cleaned = re.sub(r"<[^>]+>", "", text or "").strip()
    return cleaned if cleaned else "N/A"


def _format_duration(seconds: float) -> str:
    """Formats elapsed duration into seconds, minutes, or hours."""
    total_sec = max(0, int(round(seconds)))
    if total_sec < 60:
        return f"{seconds:.1f}s"

    hours, rem = divmod(total_sec, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours}h {minutes}m {secs}s" if hours > 0 else f"{minutes}m {secs}s"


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
    for idx, (ev, rev) in enumerate(zip(evaluations, reviews), start=1):
        q_label = ev.question_number if ev.question_number.lower() != "unknown" else str(idx)
        eval_lines.append(
            f"- [{ev.timestamp_str}] {ev.subtest_title} | Q#{q_label} ({ev.question_type}) | "
            f"User: {ev.user_selected_answer} vs AI: {ev.proposed_answer} -> {ev.alignment_status} | "
            f"ReviewBot: {rev.verdict} ({rev.confidence})"
        )

    prompt = (
        f"{coach_prompt}\n\n"
        "=== DETECTED SUBTESTS ===\n"
        + "\n".join(subtest_lines)
        + "\n\n=== QUESTION RESULTS ===\n"
        + ("\n".join(eval_lines) if eval_lines else "No questions evaluated.")
    )

    resp = generate_chat(
        model=reasoning_model,
        prompt=prompt,
        keep_alive=keep_alive,
        temperature=0.3,
    )
    return _clean_text(resp)


def build_reports(
    video_name: str,
    video_meta: dict,
    segments: List[SubtestSegment],
    evaluations: List[QuestionEvaluation],
    reviews: List[ReviewBotResult],
    coaching_notes: str,
    elapsed_seconds: float = 0.0,
) -> Tuple[str, str]:
    """
    Returns (quick_preview_md, full_summary_md).
    Structure:
      1) Answer Key (Question Number + Answer) first
      2) Per-question Review & Audit after the answers
      3) Subtest stats, improvements & study references
    """
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    elapsed_str = _format_duration(elapsed_seconds)
    total_q = len(evaluations)
    matches = sum(1 for e in evaluations if e.alignment_status == "MATCH")
    mismatches = sum(1 for e in evaluations if e.alignment_status == "MISMATCH")
    unclear = sum(1 for e in evaluations if e.alignment_status == "UNCLEAR_INPUT")
    flagged = sum(1 for r in reviews if r.verdict == "FLAG_FOR_REVIEW")

    # 1. QUICK PREVIEW
    preview_lines = [
        f"# Quick Preview — {video_name}",
        f"- **Generated At:** {generated_at} | **Processing Time:** `{elapsed_str}`",
        f"- **Detected Subtests:** {len(segments)} | **Questions:** {total_q} "
        f"(Match: {matches} | Mismatch: {mismatches} | Unclear: {unclear} | Flagged: {flagged})",
        "",
        "## Answer Key (Quick Reference)",
    ]

    if evaluations:
        for idx, ev in enumerate(evaluations, start=1):
            q_num = ev.question_number if ev.question_number.lower() != "unknown" else str(idx)
            ans = _clean_text(ev.proposed_answer)
            preview_lines.append(f"- **Q#{q_num}** ({ev.subtest_title}): **{ans}**")
    else:
        preview_lines.append("- No questions detected.")

    preview_lines.extend(
        [
            "",
            "## Subtest Summary",
        ]
    )
    if segments:
        for seg in segments:
            preview_lines.append(
                f"- **{seg.subtest_title}**: {seg.detected_question_count} questions | "
                f"Duration: `{seg.duration_str}` | Avg: `{seg.avg_seconds_per_question}s/q`"
            )
    else:
        preview_lines.append("- No distinct subtest segments detected.")

    preview_lines.extend(
        [
            "",
            "## Improvements & Study Topics",
            _clean_text(coaching_notes),
        ]
    )
    quick_preview_md = "\n".join(preview_lines)

    # 2. FULL SUMMARY (Answers first -> Review per question -> Coaching & Study References)
    full_lines = [
        f"# Full Summary — {video_name}",
        f"- **Generated At:** {generated_at} | **Processing Time:** `{elapsed_str}` | **Video Duration:** `{video_meta.get('duration_str', 'Unknown')}`",
        f"- **Subtests Detected:** {len(segments)} | **Total Questions:** {total_q} "
        f"(Match: {matches} | Mismatch: {mismatches} | Unclear: {unclear} | Review Bot Flagged: {flagged})",
        "",
        "## 1. Answers by Question",
    ]

    if evaluations:
        for idx, ev in enumerate(evaluations, start=1):
            q_num = ev.question_number if ev.question_number.lower() != "unknown" else str(idx)
            ans = _clean_text(ev.proposed_answer)
            full_lines.append(f"- **Q#{q_num}** [{ev.timestamp_str}] — Answer: **{ans}**")
    else:
        full_lines.append("- No questions detected.")

    full_lines.extend(
        [
            "",
            "## 2. Question Review",
        ]
    )

    for idx, (ev, rev) in enumerate(zip(evaluations, reviews), start=1):
        q_num = ev.question_number if ev.question_number.lower() != "unknown" else str(idx)
        notes = _clean_text(rev.issues_found)
        full_lines.extend(
            [
                f"### Q#{q_num} ({ev.subtest_title} @ {ev.timestamp_str})",
                f"- Question Type: {ev.question_type}",
                f"- Visual Clarity: {ev.visual_clarity}",
                f"- User Selected (Video): {ev.user_selected_answer}",
                f"- Hermes Proposed Answer: {_clean_text(ev.proposed_answer)}",
                f"- Alignment: {ev.alignment_status}",
                f"- Review Bot Verdict: {rev.verdict} (Confidence: {rev.confidence})",
                f"- Review Bot Notes: {notes}",
                "",
            ]
        )

    full_lines.extend(
        [
            "## 3. Subtest & Pacing Breakdown",
        ]
    )
    for seg in segments:
        full_lines.append(
            f"- **{seg.subtest_title}**: {seg.detected_question_count} questions | "
            f"Duration: `{seg.duration_str}` | Avg Pace: `{seg.avg_seconds_per_question}s/q`"
        )

    full_lines.extend(
        [
            "",
            "## 4. What to Improve, Approach Gaps & Study References",
            _clean_text(coaching_notes),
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