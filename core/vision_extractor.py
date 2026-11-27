from __future__ import annotations

import re
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict

from config.settings import PROMPTS_DIR
from utils.ollama_client import generate_chat


@dataclass
class VisionExtraction:
    frame_index: int
    timestamp_sec: float
    timestamp_str: str
    image_path: str
    subtest_title: str
    timer_text: str
    question_number: str
    question_type: str
    question_content: str
    user_selected_answer: str
    visual_clarity: str
    raw_response: str

    def to_dict(self) -> Dict:
        return asdict(self)


def load_prompt(filename: str) -> str:
    path = PROMPTS_DIR / filename
    return path.read_text(encoding="utf-8").strip()


def _extract_field(text: str, label_patterns: list[str], default: str = "Unknown") -> str:
    for pattern in label_patterns:
        match = re.search(rf"-\s*{pattern}\s*:\s*(.+)", text, flags=re.IGNORECASE)
        if match:
            value = match.group(1).strip()
            if value:
                return value
    return default


def analyze_frame_with_vision(
    frame_index: int,
    timestamp_sec: float,
    timestamp_str: str,
    image_path: str | Path,
    vision_model: str,
    keep_alive: str = "2m",
) -> VisionExtraction:
    prompt_template = load_prompt("vision_extract.txt")
    prompt = (
        f"{prompt_template}\n\n"
        f"Frame Timestamp: {timestamp_str}\n"
        "Respond strictly using the bullet field format above."
    )

    raw = generate_chat(
        model=vision_model,
        prompt=prompt,
        image_paths=[image_path],
        keep_alive=keep_alive,
        temperature=0.1,
    )

    subtest_title = _extract_field(raw, [r"Subtest Title\s*/\s*Header", r"Subtest Title"])
    timer_text = _extract_field(raw, [r"Timer\s*/\s*Remaining Time", r"Timer"])
    question_number = _extract_field(raw, [r"Question Number"])
    question_type = _extract_field(raw, [r"Question Type"], default="other").lower()
    question_content = _extract_field(raw, [r"Question Content\s*&\s*Options", r"Question Content"])
    user_selected = _extract_field(raw, [r"User Selected Answer"], default="None/Unclear")
    visual_clarity = _extract_field(
        raw,
        [r"Visual Clarity\s*/\s*Watermark Note", r"Visual Clarity"],
        default="Partial/Watermark/Small",
    )

    return VisionExtraction(
        frame_index=frame_index,
        timestamp_sec=timestamp_sec,
        timestamp_str=timestamp_str,
        image_path=str(image_path),
        subtest_title=subtest_title,
        timer_text=timer_text,
        question_number=question_number,
        question_type=question_type,
        question_content=question_content,
        user_selected_answer=user_selected,
        visual_clarity=visual_clarity,
        raw_response=raw,
    )