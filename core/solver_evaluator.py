from __future__ import annotations

import re
from dataclasses import dataclass, asdict
from typing import Dict

from core.feedback_memory import get_relevant_corrections
from core.vision_extractor import VisionExtraction, load_prompt
from utils.ollama_client import generate_chat


@dataclass
class QuestionEvaluation:
    frame_index: int
    timestamp_str: str
    subtest_title: str
    question_number: str
    question_type: str
    question_content: str
    user_selected_answer: str
    visual_clarity: str
    proposed_answer: str
    alignment_status: str
    reasoning_and_diagnosis: str
    raw_response: str

    def to_dict(self) -> Dict:
        return asdict(self)


def _parse_alignment(text: str) -> str:
    upper = text.upper()
    if "MISMATCH" in upper:
        return "MISMATCH"
    if "MATCH" in upper and "MISMATCH" not in upper:
        return "MATCH"
    return "UNCLEAR_INPUT"


def _parse_proposed_answer(text: str) -> str:
    patterns = [
        r"Proposed Answer\s*:\s*(.+)",
        r"Answer\s*:\s*(.+)",
    ]
    for pat in patterns:
        m = re.search(pat, text, flags=re.IGNORECASE)
        if m:
            return m.group(1).strip()
    return "See reasoning"


def evaluate_question_with_hermes(
    extraction: VisionExtraction,
    reasoning_model: str,
    use_past_corrections: bool = True,
    keep_alive: str = "2m",
) -> QuestionEvaluation:
    base_prompt = load_prompt("solve_and_compare.txt")
    past_lessons = (
        get_relevant_corrections(extraction.question_type, limit=3)
        if use_past_corrections
        else "Disabled"
    )

    prompt = (
        f"{base_prompt}\n\n"
        "=== EXTRACTED QUESTION DATA ===\n"
        f"- Subtest: {extraction.subtest_title}\n"
        f"- Timestamp: {extraction.timestamp_str}\n"
        f"- Question Number: {extraction.question_number}\n"
        f"- Question Type: {extraction.question_type}\n"
        f"- Question Content & Options: {extraction.question_content}\n"
        f"- User Selected Answer in Video: {extraction.user_selected_answer}\n"
        f"- Visual Clarity: {extraction.visual_clarity}\n\n"
        "=== PAST USER CORRECTIONS (LEARNED LESSONS) ===\n"
        f"{past_lessons}\n\n"
        "Format clearly with headings:\n"
        "Proposed Answer: <option/value>\n"
        "Alignment Status: <MATCH | MISMATCH | UNCLEAR_INPUT>\n"
        "Step-by-Step Reasoning & Gap Diagnosis:\n<explanation>"
    )

    raw = generate_chat(
        model=reasoning_model,
        prompt=prompt,
        keep_alive=keep_alive,
        temperature=0.2,
    )

    proposed_answer = _parse_proposed_answer(raw)
    alignment_status = _parse_alignment(raw)

    return QuestionEvaluation(
        frame_index=extraction.frame_index,
        timestamp_str=extraction.timestamp_str,
        subtest_title=extraction.subtest_title,
        question_number=extraction.question_number,
        question_type=extraction.question_type,
        question_content=extraction.question_content,
        user_selected_answer=extraction.user_selected_answer,
        visual_clarity=extraction.visual_clarity,
        proposed_answer=proposed_answer,
        alignment_status=alignment_status,
        reasoning_and_diagnosis=raw,
        raw_response=raw,
    )