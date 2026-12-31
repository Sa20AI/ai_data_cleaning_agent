
from __future__ import annotations

import pandas as pd


SEVERITY_WEIGHTS = {
    "Critical": 4,
    "High": 3,
    "Medium": 2,
    "Low": 1
}


def classify_issue(reason, severity=None):

    text = str(reason).lower()

    # Preserve a trusted severity supplied by an upstream rule.
    if severity in SEVERITY_WEIGHTS:
        return severity

    critical_keywords = [
        "missing transaction id",
        "missing primary key",
        "invalid transaction id",
        "impossible value",
        "essential business rule"
    ]

    high_keywords = [
        "negative value",
        "invalid amount",
        "invalid price",
        "invalid quantity",
        "invalid date",
        "out of range"
    ]

    medium_keywords = [
        "missing",
        "null",
        "inconsistent",
        "duplicate",
        "unknown category",
        "unexpected category"
    ]

    if any(word in text for word in critical_keywords):
        return "Critical"

    if any(word in text for word in high_keywords):
        return "High"

    if any(word in text for word in medium_keywords):
        return "Medium"

    return "Low"


def calculate_priority_score(severity, frequency=1):

    weight = SEVERITY_WEIGHTS.get(severity, 1)

    frequency = max(1, int(frequency))

    # Frequency increases priority, with a capped contribution.
    score = weight * min(frequency, 25) * 4

    return min(score, 100)


def prioritize_issues(
    anomalies,
    validation=None,
    quality_report=None
):
    """
    Build a prioritized issue report.

    Inputs:
        anomalies: anomaly dictionary containing 'anomalies'
        validation: optional validation dictionary
        quality_report: optional column quality DataFrame

    Returns:
        A DataFrame ordered by priority.
    """

    issues = []

    anomaly_items = anomalies.get("anomalies", [])

    for item in anomaly_items:

        reason = item.get(
            "reason",
            "Unspecified anomaly"
        )

        severity = classify_issue(
            reason,
            item.get("severity")
        )

        # A group of equal problems counts for as many rows as it affects.
        frequency = int(item.get("count", 1))

        issue = {
            "Issue": reason,
            "Column": item.get("column", "Unknown"),
            "Row": item.get("row", "Unknown"),
            "Severity": severity,
            "Frequency": frequency,
            "Priority Score": calculate_priority_score(
                severity,
                frequency
            ),
            "Recommended Next Step": (
                "Investigate and verify the affected record."
            )
        }

        issues.append(issue)

    # Add validation errors.
    if validation:

        for error in validation.get("errors", []):

            severity = classify_issue(error)

            issues.append({
                "Issue": str(error),
                "Column": "Multiple / Unknown",
                "Row": "Multiple / Unknown",
                "Severity": severity,
                "Frequency": 1,
                "Priority Score": calculate_priority_score(
                    severity
                ),
                "Recommended Next Step": (
                    "Review validation rule and correct "
                    "the underlying issue."
                )
            })

        for warning in validation.get("warnings", []):

            severity = classify_issue(warning)

            issues.append({
                "Issue": str(warning),
                "Column": "Multiple / Unknown",
                "Row": "Multiple / Unknown",
                "Severity": severity,
                "Frequency": 1,
                "Priority Score": calculate_priority_score(
                    severity
                ),
                "Recommended Next Step": (
                    "Review the warning and determine "
                    "whether corrective action is needed."
                )
            })

    columns = [
        "Issue",
        "Column",
        "Row",
        "Severity",
        "Frequency",
        "Priority Score",
        "Recommended Next Step"
    ]

    report = pd.DataFrame(
        issues,
        columns=columns
    )

    if report.empty:
        return report

    severity_order = {
        "Critical": 0,
        "High": 1,
        "Medium": 2,
        "Low": 3
    }

    report["_order"] = report["Severity"].map(
        severity_order
    )

    report = report.sort_values(
        by=["_order", "Priority Score"],
        ascending=[True, False]
    )

    report = report.drop(
        columns=["_order"]
    ).reset_index(drop=True)

    return report


def issue_summary(report):

    if report.empty:
        return {
            "total_issues": 0,
            "critical": 0,
            "high": 0,
            "medium": 0,
            "low": 0
        }

    counts = report["Severity"].value_counts()

    return {
        "total_issues": len(report),
        "critical": int(counts.get("Critical", 0)),
        "high": int(counts.get("High", 0)),
        "medium": int(counts.get("Medium", 0)),
        "low": int(counts.get("Low", 0))
    }
