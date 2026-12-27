
from __future__ import annotations

from typing import Any


# =====================================================
# DRIFT RECOMMENDATION RULES
# =====================================================

def _get_recommendation(drift_type: str) -> dict[str, str]:
    """
    Return an explanation, possible impact and recommended
    action based on the detected drift type.
    """

    recommendations = {

        "Mean shift": {
            "explanation": (
                "The numerical column's average value has "
                "changed compared with its baseline."
            ),
            "possible_impact": (
                "Historical assumptions and reports based on "
                "the previous numerical distribution may no "
                "longer accurately represent current data."
            ),
            "recommended_action": (
                "Investigate the source of the numerical change. "
                "Check recent data imports, business changes, "
                "calculation logic and upstream transformations."
            ),
        },

        "Category frequency change": {
            "explanation": (
                "The frequency of one or more categories has "
                "changed compared with the baseline."
            ),
            "possible_impact": (
                "Reports, segmentation and analyses based on "
                "historical category proportions may become "
                "less representative."
            ),
            "recommended_action": (
                "Review the affected category, investigate "
                "new or changing business patterns, and check "
                "whether upstream systems changed category values."
            ),
        },

        "Missing value change": {
            "explanation": (
                "The percentage of missing values in this "
                "column has changed compared with the baseline."
            ),
            "possible_impact": (
                "Data completeness may have changed, potentially "
                "affecting analysis, reporting and downstream models."
            ),
            "recommended_action": (
                "Investigate the source system and data ingestion "
                "process. Check whether fields are being omitted "
                "or whether extraction rules have changed."
            ),
        },

        "Data type change": {
            "explanation": (
                "The detected data type of this column differs "
                "from its baseline data type."
            ),
            "possible_impact": (
                "Type inconsistencies can affect calculations, "
                "filtering, transformations and downstream applications."
            ),
            "recommended_action": (
                "Inspect the incoming values and source schema. "
                "Confirm whether the type change is intentional "
                "before modifying conversion rules."
            ),
        },
    }

    return recommendations.get(
        drift_type,
        {
            "explanation": (
                "An unexpected data distribution or schema "
                "change was detected."
            ),
            "possible_impact": (
                "The change may affect data quality or "
                "downstream processing."
            ),
            "recommended_action": (
                "Inspect the affected column and compare "
                "the current dataset with the saved baseline."
            ),
        },
    )


# =====================================================
# PRIORITY CLASSIFICATION
# =====================================================

def _get_priority(severity: str) -> str:
    """
    Convert drift severity into recommendation priority.
    """

    severity = str(severity).strip().lower()

    if severity == "high":
        return "Critical"

    if severity == "medium":
        return "High"

    return "Normal"


# =====================================================
# MAIN DRIFT RECOMMENDATION AGENT
# =====================================================

def generate_drift_recommendations(
    drift_result: dict[str, Any]
) -> dict[str, Any]:
    """
    Generate actionable recommendations from drift findings.

    This function does not modify the dataset or baseline.
    It only explains detected drift and suggests actions.
    """

    if not isinstance(drift_result, dict):
        raise TypeError(
            "Drift result must be a dictionary."
        )

    overall_status = drift_result.get(
        "overall_status",
        "Unknown"
    )

    if overall_status in [
        "Baseline Not Found",
        "Disabled",
        "Unknown",
    ]:

        return {
            "dataset_name": drift_result.get("dataset_name"),
            "overall_status": overall_status,
            "total_recommendations": 0,
            "requires_human_review": False,
            "summary": (
                "Recommendations cannot be generated because "
                "a valid drift comparison is unavailable."
            ),
            "priority_counts": {
                "Critical": 0,
                "High": 0,
                "Normal": 0,
            },
            "recommendations": [],
        }

    findings = drift_result.get(
        "drift_results",
        []
    )

    if not isinstance(findings, list):
        raise ValueError(
            "Drift results must be a list."
        )

    recommendations = []

    for finding in findings:

        if not isinstance(finding, dict):
            continue

        column = str(
            finding.get("column", "Unknown")
        )

        drift_type = str(
            finding.get("drift_type", "Unknown")
        )

        severity = str(
            finding.get("severity", "Low")
        ).strip().title()

        recommendation = _get_recommendation(
            drift_type
        )

        priority = _get_priority(
            severity
        )

        human_review_required = (
            severity == "High"
        )

        recommendations.append({

            "column": column,

            "drift_type": drift_type,

            "severity": severity,

            "priority": priority,

            "baseline_value": finding.get(
                "baseline_value"
            ),

            "current_value": finding.get(
                "current_value"
            ),

            "change_pct": finding.get(
                "change_pct"
            ),

            "category": finding.get(
                "category"
            ),

            "explanation": recommendation[
                "explanation"
            ],

            "possible_impact": recommendation[
                "possible_impact"
            ],

            "recommended_action": recommendation[
                "recommended_action"
            ],

            "human_review_required": (
                human_review_required
            ),
        })

    priority_counts = {
        "Critical": 0,
        "High": 0,
        "Normal": 0,
    }

    for item in recommendations:

        priority_counts[
            item["priority"]
        ] += 1

    requires_human_review = any(
        item["human_review_required"]
        for item in recommendations
    )

    if not recommendations:

        summary = (
            "No column-level drift findings require "
            "corrective recommendations."
        )

    elif priority_counts["Critical"] > 0:

        summary = (
            "Critical drift findings require immediate "
            "investigation and human review."
        )

    elif priority_counts["High"] > 0:

        summary = (
            "Meaningful drift has been detected. "
            "Review the recommended actions."
        )

    else:

        summary = (
            "Minor drift findings were detected. "
            "Continue monitoring the affected columns."
        )

    return {

        "dataset_name": drift_result.get(
            "dataset_name"
        ),

        "overall_status": overall_status,

        "total_recommendations": len(
            recommendations
        ),

        "requires_human_review": (
            requires_human_review
        ),

        "summary": summary,

        "priority_counts": priority_counts,

        "recommendations": recommendations,
    }
