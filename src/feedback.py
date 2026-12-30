
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parent.parent
FEEDBACK_FILE = Path(
    os.getenv("AI_CLEANER_LOG_DIR") or PROJECT_ROOT / "logs"
) / "feedback.jsonl"


def save_feedback(
    dataset_name: str,
    column_name: str,
    recommendation: str,
    helpful: bool,
    comments: str = "",
    feedback_file: str | Path = FEEDBACK_FILE,
) -> dict[str, Any]:
    """Save feedback about a data-cleaning recommendation."""

    if not isinstance(dataset_name, str) or not dataset_name.strip():
        raise ValueError("dataset_name must be a non-empty string.")

    if not isinstance(column_name, str) or not column_name.strip():
        raise ValueError("column_name must be a non-empty string.")

    if not isinstance(recommendation, str) or not recommendation.strip():
        raise ValueError("recommendation must be a non-empty string.")

    if not isinstance(helpful, bool):
        raise ValueError("helpful must be a boolean.")

    if not isinstance(comments, str):
        raise ValueError("comments must be a string.")

    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "dataset_name": dataset_name.strip(),
        "column_name": column_name.strip(),
        "recommendation": recommendation.strip(),
        "helpful": helpful,
        "comments": comments.strip(),
    }

    path = Path(feedback_file)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")

    return record


def load_feedback(
    feedback_file: str | Path = FEEDBACK_FILE,
) -> list[dict[str, Any]]:
    """Load previously saved feedback records."""

    path = Path(feedback_file)

    if not path.exists():
        return []

    records = []

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid feedback JSON on line {line_number}."
                ) from exc

            if not isinstance(record, dict):
                raise ValueError(
                    f"Feedback record on line {line_number} must be an object."
                )

            records.append(record)

    return records


def get_feedback_summary(
    feedback_file: str | Path = FEEDBACK_FILE,
) -> dict[str, Any]:
    """Return a summary of recorded user feedback."""

    records = load_feedback(feedback_file)

    helpful_count = sum(
        1 for record in records if record.get("helpful") is True
    )

    not_helpful_count = sum(
        1 for record in records if record.get("helpful") is False
    )

    total = len(records)

    helpful_percentage = (
        round((helpful_count / total) * 100, 2)
        if total > 0
        else 0.0
    )

    return {
        "total_feedback": total,
        "helpful_count": helpful_count,
        "not_helpful_count": not_helpful_count,
        "helpful_percentage": helpful_percentage,
    }
