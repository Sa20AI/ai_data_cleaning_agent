
import pandas as pd
import pytest

from src.root_cause_agent import (
    analyze_root_causes,
    root_cause_report
)


def test_analyze_negative_value_root_cause():
    df = pd.DataFrame({
        "quantity": [2, -5, 3]
    })

    anomaly_result = {
        "anomalies": [
            {
                "row": 1,
                "column": "quantity",
                "value": -5,
                "reason": "Negative value detected",
                "severity": "High"
            }
        ]
    }

    result = analyze_root_causes(df, anomaly_result)

    assert result["summary"]["total_findings"] == 1

    finding = result["findings"][0]

    assert finding["column"] == "quantity"
    assert finding["severity"] == "High"
    assert "Negative values" in finding["possible_root_cause"]
    assert "original transaction" in finding["recommended_action"]


def test_analyze_statistical_outlier():
    df = pd.DataFrame({
        "amount": [10, 20, 30, 1000]
    })

    anomaly_result = {
        "anomalies": [
            {
                "row": 3,
                "column": "amount",
                "value": 1000,
                "reason": "Statistical outlier detected",
                "severity": "Medium"
            }
        ]
    }

    result = analyze_root_causes(df, anomaly_result)

    finding = result["findings"][0]

    assert "statistical distribution" in finding["possible_root_cause"]
    assert "source record" in finding["recommended_action"]


def test_analyze_calculation_mismatch():
    df = pd.DataFrame({
        "quantity": [2],
        "price_per_unit": [10],
        "total_spent": [100]
    })

    anomaly_result = {
        "anomalies": [
            {
                "row": 0,
                "column": "total_spent",
                "value": 100,
                "reason": "Quantity and price calculation mismatch",
                "severity": "High"
            }
        ]
    }

    result = analyze_root_causes(df, anomaly_result)

    finding = result["findings"][0]

    assert "inconsistently" in finding["possible_root_cause"]
    assert "Recalculate" in finding["recommended_action"]


def test_analyze_missing_value():
    df = pd.DataFrame({
        "name": ["Alice", None]
    })

    anomaly_result = {
        "anomalies": [
            {
                "row": 1,
                "column": "name",
                "value": None,
                "reason": "Missing value detected",
                "severity": "Medium"
            }
        ]
    }

    result = analyze_root_causes(df, anomaly_result)

    finding = result["findings"][0]

    assert "source system" in finding["possible_root_cause"]
    assert "original source" in finding["recommended_action"]


def test_analyze_duplicate_record():
    df = pd.DataFrame({
        "name": ["Alice", "Alice"]
    })

    anomaly_result = {
        "anomalies": [
            {
                "row": 1,
                "column": "name",
                "value": "Alice",
                "reason": "Duplicate record detected",
                "severity": "Medium"
            }
        ]
    }

    result = analyze_root_causes(df, anomaly_result)

    finding = result["findings"][0]

    assert "imported or" in finding["possible_root_cause"]
    assert "Compare the records" in finding["recommended_action"]


def test_root_cause_summary():
    df = pd.DataFrame({
        "quantity": [-2, 3],
        "amount": [100, 1000]
    })

    anomaly_result = {
        "anomalies": [
            {
                "row": 0,
                "column": "quantity",
                "value": -2,
                "reason": "Negative value detected",
                "severity": "High"
            },
            {
                "row": 1,
                "column": "amount",
                "value": 1000,
                "reason": "Statistical outlier detected",
                "severity": "Medium"
            }
        ]
    }

    result = analyze_root_causes(df, anomaly_result)

    summary = result["summary"]

    assert summary["total_findings"] == 2
    assert summary["affected_columns"] == 2
    assert summary["findings_by_severity"]["High"] == 1
    assert summary["findings_by_severity"]["Medium"] == 1


def test_empty_anomaly_result():
    df = pd.DataFrame({
        "name": ["Alice", "Bob"]
    })

    result = analyze_root_causes(
        df,
        {"anomalies": []}
    )

    assert result["summary"]["total_findings"] == 0
    assert result["summary"]["affected_columns"] == 0
    assert result["findings"] == []


def test_root_cause_report():
    result = {
        "findings": [
            {
                "row": 1,
                "column": "quantity",
                "value": -5,
                "issue": "Negative value detected",
                "severity": "High",
                "possible_root_cause": "Incorrect data entry",
                "recommended_action": "Verify the source record."
            }
        ]
    }

    report = root_cause_report(result)

    assert isinstance(report, pd.DataFrame)
    assert len(report) == 1
    assert "column" in report.columns
    assert "possible_root_cause" in report.columns


def test_invalid_dataframe_raises_error():
    with pytest.raises(ValueError):
        analyze_root_causes(
            None,
            {"anomalies": []}
        )


def test_invalid_anomaly_result_raises_error():
    df = pd.DataFrame({
        "name": ["Alice"]
    })

    with pytest.raises(ValueError):
        analyze_root_causes(df, [])


def test_empty_root_cause_report():
    result = {
        "findings": []
    }

    report = root_cause_report(result)

    assert isinstance(report, pd.DataFrame)
    assert report.empty
