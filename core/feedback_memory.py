from __future__ import annotations

import json
from datetime import datetime
from typing import Dict, List

from config.settings import CORRECTIONS_FILE


def save_correction(
    subtest_title: str,
    question_type: str,
    question_snippet: str,
    ai_proposed_answer: str,
    corrected_answer: str,
    user_note: str,
) -> None:
    CORRECTIONS_FILE.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "subtest_title": subtest_title,
        "question_type": question_type,
        "question_snippet": question_snippet[:300],
        "ai_proposed_answer": ai_proposed_answer,
        "corrected_answer": corrected_answer,
        "user_note": user_note.strip(),
    }
    with open(CORRECTIONS_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def load_all_corrections() -> List[Dict]:
    if not CORRECTIONS_FILE.exists():
        return []
    records: List[Dict] = []
    with open(CORRECTIONS_FILE, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return records


def get_relevant_corrections(question_type: str, limit: int = 3) -> str:
    records = load_all_corrections()
    if not records:
        return "None"

    matched = [
        r for r in records
        if r.get("question_type", "").lower() == question_type.lower()
    ]
    selected = (matched or records)[-limit:]

    lines = []
    for idx, r in enumerate(selected, start=1):
        lines.append(
            f"{idx}. [{r.get('question_type', 'other')}] Snippet: {r.get('question_snippet', '')} | "
            f"Corrected Answer: {r.get('corrected_answer', '')} | Lesson: {r.get('user_note', '')}"
        )
    return "\n".join(lines)