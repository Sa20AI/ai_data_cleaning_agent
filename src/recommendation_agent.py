
import os
import json

from pydantic import BaseModel, Field


class CorrectionRecommendation(BaseModel):

    issue: str

    recommended_action: str

    suggested_value: str | None = None

    confidence: float = Field(
        ge=0,
        le=1
    )

    explanation: str

    requires_human_approval: bool = True


def generate_recommendations(anomalies, profile):

    recommendations = []

    if not os.getenv("OPENAI_API_KEY"):

        return [{
            "issue": item["reason"],
            "recommended_action": "Manual investigation",
            "suggested_value": None,
            "confidence": 0.0,
            "explanation": (
                "AI API key unavailable. "
                "Please investigate manually."
            ),
            "requires_human_approval": True
        } for item in anomalies.get("anomalies", [])]

    from langchain_openai import ChatOpenAI

    model = ChatOpenAI(
        model=os.getenv(
            "OPENAI_MODEL",
            "gpt-4.1-mini"
        ),
        temperature=0
    )

    structured_model = model.with_structured_output(
        CorrectionRecommendation
    )

    for item in anomalies.get("anomalies", []):

        prompt = f"""
        You are a professional data quality analyst.

        Analyze this data issue:

        {json.dumps(item, default=str)}

        Dataset profile:

        {json.dumps(profile, default=str)}

        Recommend a safe correction or investigation action.

        Rules:
        - Never invent missing information.
        - Never assume an unusual value is incorrect.
        - Do not invent transaction values.
        - Never recommend silent deletion.
        - Require human approval for every correction.
        - If the correct value cannot be established,
          recommend manual investigation.
        """

        try:

            result = structured_model.invoke(prompt)

            recommendations.append(
                result.model_dump()
            )

        except Exception as e:

            recommendations.append({
                "issue": item["reason"],
                "recommended_action": "Manual investigation",
                "suggested_value": None,
                "confidence": 0.0,
                "explanation": str(e),
                "requires_human_approval": True
            })

    return recommendations
