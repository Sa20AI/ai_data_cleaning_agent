
import pandas as pd

from src.issue_prioritization import (
    classify_issue,
    calculate_priority_score,
    prioritize_issues,
    issue_summary
)


def test_classify_critical_issue():
    result = classify_issue("Missing transaction id")

    assert result == "Critical"


def test_classify_high_issue():
    result = classify_issue("Negative value detected")

    assert result == "High"


def test_classify_medium_issue():
    result = classify_issue("Duplicate records detected")

    assert result == "Medium"


def test_classify_low_issue():
    result = classify_issue("Unusual formatting detected")

    assert result == "Low"


def test_preserve_supplied_severity():
    result = classify_issue(
        "Some issue",
        severity="Critical"
    )

    assert result == "Critical"


def test_calculate_priority_score():
    assert calculate_priority_score("Critical", 1) == 16
    assert calculate_priority_score("High", 1) == 12
    assert calculate_priority_score("Medium", 1) == 8
    assert calculate_priority_score("Low", 1) == 4


def test_priority_score_is_capped_at_100():
    result = calculate_priority_score("Critical", 100)

    assert result == 100


def test_prioritize_issues():
    anomalies = {
        "anomalies": [
            {
                "reason": "Negative value detected",
                "column": "quantity",
                "row": 2,
                "severity": "High"
            },
            {
                "reason": "Missing transaction id",
                "column": "transaction_id",
                "row": 5,
                "severity": "Critical"
            },
            {
                "reason": "Duplicate records detected",
                "column": "customer_name",
                "row": 8,
                "severity": "Medium"
            }
        ]
    }

    report = prioritize_issues(anomalies)

    assert isinstance(report, pd.DataFrame)
    assert len(report) == 3

    assert report.iloc[0]["Severity"] == "Critical"
    assert report.iloc[1]["Severity"] == "High"
    assert report.iloc[2]["Severity"] == "Medium"


def test_validation_issues_are_included():
    anomalies = {"anomalies": []}

    validation = {
        "errors": ["Negative value detected"],
        "warnings": ["Missing optional information"]
    }

    report = prioritize_issues(
        anomalies,
        validation
    )

    assert len(report) == 2
    assert "High" in report["Severity"].values
    assert "Medium" in report["Severity"].values


def test_issue_summary():
    anomalies = {
        "anomalies": [
            {
                "reason": "Missing transaction id",
                "severity": "Critical"
            },
            {
                "reason": "Negative value detected",
                "severity": "High"
            },
            {
                "reason": "Duplicate records",
                "severity": "Medium"
            },
            {
                "reason": "Unusual formatting",
                "severity": "Low"
            }
        ]
    }

    report = prioritize_issues(anomalies)
    summary = issue_summary(report)

    assert summary["total_issues"] == 4
    assert summary["critical"] == 1
    assert summary["high"] == 1
    assert summary["medium"] == 1
    assert summary["low"] == 1


def test_empty_issue_summary():
    report = prioritize_issues({
        "anomalies": []
    })

    summary = issue_summary(report)

    assert summary["total_issues"] == 0
    assert summary["critical"] == 0
    assert summary["high"] == 0
    assert summary["medium"] == 0
    assert summary["low"] == 0
