
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

from src.feedback import load_feedback, FEEDBACK_FILE


def analyze_feedback(
    feedback_file: str | Path = FEEDBACK_FILE,
    minimum_feedback: int = 2,
    negative_feedback_threshold: float = 50.0,
) -> dict[str, Any]:
    """
    Analyse user feedback and identify recommendation patterns.

    This agent generates learning insights. It does not automatically
    modify or retrain the AI recommendation model.
    """

    if not isinstance(minimum_feedback, int) or isinstance(
        minimum_feedback, bool
    ) or minimum_feedback < 1:
        raise ValueError("minimum_feedback must be a positive integer.")

    if not isinstance(negative_feedback_threshold, (int, float)):
        raise ValueError(
            "negative_feedback_threshold must be numeric."
        )

    if not 0 <= negative_feedback_threshold <= 100:
        raise ValueError(
            "negative_feedback_threshold must be between 0 and 100."
        )

    records = load_feedback(feedback_file)

    total_feedback = len(records)

    if total_feedback == 0:
        return {
            "total_feedback": 0,
            "helpful_count": 0,
            "not_helpful_count": 0,
            "helpful_percentage": 0.0,
            "patterns": [],
            "column_insights": [],
            "learning_insights": [
                "No feedback is available yet. Collect user feedback "
                "to identify recommendation improvement opportunities."
            ],
            "status": "No Feedback Available",
        }

    helpful_count = sum(
        1 for record in records
        if record.get("helpful") is True
    )

    not_helpful_count = sum(
        1 for record in records
        if record.get("helpful") is False
    )

    helpful_percentage = round(
        helpful_count / total_feedback * 100,
        2,
    )

    recommendation_groups = defaultdict(
        lambda: {
            "total": 0,
            "helpful": 0,
            "not_helpful": 0,
            "column": "",
            "recommendation": "",
        }
    )

    column_groups = defaultdict(
        lambda: {
            "total": 0,
            "helpful": 0,
            "not_helpful": 0,
        }
    )

    for record in records:
        column = str(
            record.get("column_name", "Unknown")
        ).strip()

        recommendation = str(
            record.get("recommendation", "Unknown")
        ).strip()

        group_key = (column, recommendation)

        group = recommendation_groups[group_key]
        group["column"] = column
        group["recommendation"] = recommendation
        group["total"] += 1

        column_group = column_groups[column]
        column_group["total"] += 1

        if record.get("helpful") is True:
            group["helpful"] += 1
            column_group["helpful"] += 1

        elif record.get("helpful") is False:
            group["not_helpful"] += 1
            column_group["not_helpful"] += 1

    patterns = []

    for group in recommendation_groups.values():
        total = group["total"]

        helpful_rate = round(
            group["helpful"] / total * 100,
            2,
        )

        not_helpful_rate = round(
            group["not_helpful"] / total * 100,
            2,
        )

        if total < minimum_feedback:
            continue

        pattern = {
            "column": group["column"],
            "recommendation": group["recommendation"],
            "total_feedback": total,
            "helpful_count": group["helpful"],
            "not_helpful_count": group["not_helpful"],
            "helpful_percentage": helpful_rate,
            "not_helpful_percentage": not_helpful_rate,
        }

        if not_helpful_rate >= negative_feedback_threshold:
            pattern["finding"] = "Needs Improvement"
            pattern["suggested_action"] = (
                "Review this recommendation logic and consider "
                "improving its explanation or suggested correction."
            )

        else:
            pattern["finding"] = "Generally Helpful"
            pattern["suggested_action"] = (
                "Continue monitoring this recommendation."
            )

        patterns.append(pattern)

    column_insights = []

    for column, group in column_groups.items():
        total = group["total"]

        column_insights.append({
            "column": column,
            "total_feedback": total,
            "helpful_count": group["helpful"],
            "not_helpful_count": group["not_helpful"],
            "helpful_percentage": round(
                group["helpful"] / total * 100,
                2,
            ),
        })

    patterns.sort(
        key=lambda item: (
            item["not_helpful_percentage"],
            item["total_feedback"],
        ),
        reverse=True,
    )

    column_insights.sort(
        key=lambda item: (
            item["not_helpful_count"],
            item["total_feedback"],
        ),
        reverse=True,
    )

    learning_insights = []

    improvement_patterns = [
        pattern for pattern in patterns
        if pattern["finding"] == "Needs Improvement"
    ]

    if improvement_patterns:
        learning_insights.append(
            f"{len(improvement_patterns)} recommendation pattern(s) "
            "may need improvement based on user feedback."
        )

    if helpful_percentage >= 75:
        learning_insights.append(
            "Most submitted feedback is positive. Continue monitoring "
            "recommendation quality."
        )

    elif helpful_percentage < 50:
        learning_insights.append(
            "Overall user feedback is below 50% helpful. "
            "Review recommendation quality and correctness."
        )

    else:
        learning_insights.append(
            "Feedback is mixed. Review negative feedback to identify "
            "opportunities for improvement."
        )

    if not patterns:
        learning_insights.append(
            "More feedback is needed to identify repeated "
            "recommendation patterns."
        )

    return {
        "total_feedback": total_feedback,
        "helpful_count": helpful_count,
        "not_helpful_count": not_helpful_count,
        "helpful_percentage": helpful_percentage,
        "patterns": patterns,
        "column_insights": column_insights,
        "learning_insights": learning_insights,
        "status": "Analysis Completed",
    }
