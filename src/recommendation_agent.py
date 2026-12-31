
import json
import logging
from typing import Optional

from pydantic import BaseModel

from .ai_provider import ask, explain_error, setup_problem
from .auto_clean import normalize_name


logger = logging.getLogger(__name__)

# Performance settings
REQUEST_TIMEOUT = 30
MAX_AI_ANOMALIES = 20


class CorrectionRecommendation(BaseModel):
    issue: str
    recommended_action: str
    suggested_value: Optional[str]
    confidence: float
    explanation: str


class RecommendationBatch(BaseModel):
    recommendations: list[CorrectionRecommendation]


def manual_recommendation(item, explanation=None):
    return {
        "issue": item.get("reason", "Unspecified data issue"),
        "recommended_action": "Manual investigation",
        "suggested_value": None,
        "confidence": 0.0,
        "explanation": explanation or (
            "AI recommendation unavailable. "
            "Please investigate this issue manually."
        ),
        "requires_human_approval": True
    }


def disliked_advice(patterns, columns, limit=5):
    """Advice that reviewers repeatedly rated unhelpful for these columns."""
    return [
        {"column": p["column"], "advice": p["recommendation"]}
        for p in patterns or []
        if p.get("finding") == "Needs Improvement" and p["column"] in columns
    ][:limit]


def generate_recommendations(anomalies, profile, feedback_patterns=None):

    anomaly_items = anomalies.get("anomalies", [])

    if not anomaly_items:
        return []

    # If API key is unavailable, use safe fallback.
    problem = setup_problem()
    if problem:
        return [
            manual_recommendation(
                item,
                f"{problem} Please investigate manually."
            )
            for item in anomaly_items
        ]

    # Send only the columns in question, and no example values.
    wanted = {item.get("column") for item in anomaly_items}
    profile = {
        "rows": (profile or {}).get("rows"),
        "columns": [
            {k: v for k, v in column.items() if k != "examples"}
            for column in (profile or {}).get("columns_profile", [])
            if normalize_name(column.get("name", "")) in wanted
        ],
    }

    # Keep AI input manageable.
    ai_items = anomaly_items[:MAX_AI_ANOMALIES]

    remaining_items = anomaly_items[MAX_AI_ANOMALIES:]

    try:
        prompt = f"""
You are a professional data quality analyst.

Analyze the following dataset anomalies and provide
one recommendation for each anomaly.

ANOMALIES:
{json.dumps(ai_items, default=str)}

DATASET PROFILE:
{json.dumps(profile, default=str)}

ADVICE REVIEWERS RATED UNHELPFUL (offer something different):
{json.dumps(disliked_advice(feedback_patterns, wanted), default=str)}

RULES:
1. Never invent missing information.
2. Never assume unusual values are incorrect.
3. Never invent transaction values.
4. Never recommend silent deletion.
5. Every correction requires human approval.
6. If the correct value cannot be established,
   recommend manual investigation.
7. Return one recommendation for every supplied anomaly.
8. Keep explanations concise.
9. Confidence must be between 0 and 1.
"""

        result = ask(prompt, RecommendationBatch, REQUEST_TIMEOUT)

        recommendations = [
            {
                **recommendation.model_dump(),
                "confidence": min(max(recommendation.confidence, 0.0), 1.0),
                "requires_human_approval": True,
            }
            for recommendation in result.recommendations[:len(ai_items)]
        ]

        # If the model returns fewer recommendations,
        # manually flag the unmatched anomalies.
        if len(recommendations) < len(ai_items):
            for item in ai_items[len(recommendations):]:
                recommendations.append(
                    manual_recommendation(
                        item,
                        "AI did not return a recommendation "
                        "for this anomaly."
                    )
                )

        # Anomalies beyond the batch limit are not sent to AI.
        for item in remaining_items:
            recommendations.append(
                manual_recommendation(
                    item,
                    "AI batch limit reached. "
                    "Manual investigation required."
                )
            )

        return recommendations

    except Exception as error:

        logger.exception(
            "AI recommendation generation failed"
        )

        return [
            manual_recommendation(
                item,
                f"{explain_error(error)} "
                "Please investigate manually."
            )
            for item in anomaly_items
        ]
