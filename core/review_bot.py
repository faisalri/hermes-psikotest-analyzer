from __future__ import annotations

import re
from dataclasses import dataclass, asdict
from typing import Dict

from core.solver_evaluator import QuestionEvaluation
from core.vision_extractor import load_prompt
from utils.ollama_client import generate_chat


@dataclass
class ReviewBotResult:
    verdict: str
    confidence: str
    issues_found: str
    raw_response: str

    def to_dict(self) -> Dict:
        return asdict(self)


def audit_evaluation_with_review_bot(
    evaluation: QuestionEvaluation,
    reasoning_model: str,
    keep_alive: str = "2m",
) -> ReviewBotResult:
    # Deterministic pre-check for blurry/watermarked frames
    clarity_lower = evaluation.visual_clarity.lower()
    if any(flag in clarity_lower for flag in ("watermark", "small", "partial", "unclear")):
        heuristic_note = (
            "Visual frame has watermark/small resolution; treat visual pattern diagnosis "
            "as advisory and double-check the cropped frame manually."
        )
    else:
        heuristic_note = "Frame clarity reported as acceptable."

    bot_prompt = load_prompt("review_bot.txt")
    prompt = (
        f"{bot_prompt}\n\n"
        "=== DRAFT EVALUATION TO AUDIT ===\n"
        f"- Question Type: {evaluation.question_type}\n"
        f"- Visual Clarity: {evaluation.visual_clarity} ({heuristic_note})\n"
        f"- Question Content: {evaluation.question_content}\n"
        f"- User Selected Answer: {evaluation.user_selected_answer}\n"
        f"- Proposed Answer: {evaluation.proposed_answer}\n"
        f"- Alignment Status: {evaluation.alignment_status}\n"
        f"- Draft Reasoning:\n{evaluation.reasoning_and_diagnosis}\n"
    )

    raw = generate_chat(
        model=reasoning_model,
        prompt=prompt,
        keep_alive=keep_alive,
        temperature=0.1,
    )

    verdict = "FLAG_FOR_REVIEW" if "FLAG_FOR_REVIEW" in raw.upper() else "PASS"
    if "watermark" in clarity_lower or "small" in clarity_lower:
        verdict = "FLAG_FOR_REVIEW"

    conf_match = re.search(r"Final Confidence\s*:\s*(High|Medium|Low)", raw, flags=re.IGNORECASE)
    confidence = conf_match.group(1).capitalize() if conf_match else (
        "Low" if verdict == "FLAG_FOR_REVIEW" else "Medium"
    )

    issues_match = re.search(r"Issues Found\s*:\s*(.+)", raw, flags=re.IGNORECASE | re.DOTALL)
    issues_found = issues_match.group(1).strip() if issues_match else heuristic_note

    return ReviewBotResult(
        verdict=verdict,
        confidence=confidence,
        issues_found=issues_found,
        raw_response=raw,
    )