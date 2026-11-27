from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

from core.video_processor import format_timestamp
from core.vision_extractor import VisionExtraction


@dataclass
class SubtestSegment:
    segment_id: int
    subtest_title: str
    start_sec: float
    end_sec: float
    duration_sec: float
    duration_str: str
    detected_question_count: int
    avg_seconds_per_question: float
    items: List[VisionExtraction] = field(default_factory=list)


def is_active_question_frame(item: VisionExtraction) -> bool:
    content = item.question_content.strip().lower()
    if not content or content in {"unknown", "none", "n/a"}:
        return False
    # Filter out generic login/verification/lobby screens when no options/question appear
    lobby_markers = ("face verification", "camera check", "login", "welcome to the test")
    if any(marker in content for marker in lobby_markers) and item.question_number.lower() == "unknown":
        return False
    return True


def build_subtest_segments(extractions: List[VisionExtraction]) -> List[SubtestSegment]:
    active_items = [x for x in extractions if is_active_question_frame(x)]
    if not active_items:
        return []

    # Deduplicate consecutive frames showing the exact same question number & subtest
    consolidated: List[VisionExtraction] = []
    for item in active_items:
        if not consolidated:
            consolidated.append(item)
            continue

        prev = consolidated[-1]
        same_subtest = item.subtest_title.lower() == prev.subtest_title.lower()
        same_q_num = (
            item.question_number.lower() != "unknown"
            and item.question_number.lower() == prev.question_number.lower()
        )
        same_content = item.question_content[:80].lower() == prev.question_content[:80].lower()

        if same_subtest and (same_q_num or same_content):
            # Keep the later frame in the same question because it is more likely to show the user's selected answer
            consolidated[-1] = item
        else:
            consolidated.append(item)

    segments: List[SubtestSegment] = []
    current_group: List[VisionExtraction] = []
    current_title = consolidated[0].subtest_title

    for item in consolidated:
        title = item.subtest_title if item.subtest_title.lower() != "unknown" else current_title
        if not current_group:
            current_title = title
            current_group.append(item)
            continue

        if title.lower() == current_title.lower():
            current_group.append(item)
        else:
            segments.append(_finalize_segment(len(segments) + 1, current_title, current_group))
            current_title = title
            current_group = [item]

    if current_group:
        segments.append(_finalize_segment(len(segments) + 1, current_title, current_group))

    return segments


def _finalize_segment(
    segment_id: int,
    title: str,
    items: List[VisionExtraction],
) -> SubtestSegment:
    start_sec = items[0].timestamp_sec
    end_sec = items[-1].timestamp_sec
    duration_sec = max(1.0, end_sec - start_sec)
    q_count = len(items)
    avg_sec = round(duration_sec / max(1, q_count), 1)

    return SubtestSegment(
        segment_id=segment_id,
        subtest_title=title if title else f"Subtest {segment_id}",
        start_sec=start_sec,
        end_sec=end_sec,
        duration_sec=round(duration_sec, 1),
        duration_str=format_timestamp(duration_sec),
        detected_question_count=q_count,
        avg_seconds_per_question=avg_sec,
        items=items,
    )