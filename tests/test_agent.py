
import pandas as pd
import pytest
from unittest.mock import patch

from src.agent import run_pipeline


@pytest.fixture
def sample_dataframe():
    return pd.DataFrame({
        "Customer Name ": [
            " Alice ",
            "Bob",
            "Charlie",
            "David"
        ],
        "quantity": [-2, 3, 4, 5],
        "price_per_unit": [10, 10, 10, 10],
        "total_spent": [-20, 30, 40, 50]
    })


@pytest.fixture
def sample_config():
    return {
        "llm_enabled": False,
        "max_repair_rounds": 1,
        "cleaning": {
            "normalize_column_names": True,
            "normalize_text": True,
            "collapse_whitespace": True,
            "standardize_missing_values": True,
            "drop_exact_duplicates": True,
            "numeric_columns": [
                "quantity",
                "price_per_unit",
                "total_spent"
            ],
            "date_columns": [],
            "category_mappings": {},
            "default_missing_strategy": "preserve",
            "missing_strategies": {}
        }
    }


def test_pipeline_runs_successfully(
    sample_dataframe,
    sample_config
):
    with patch(
        "src.agent.build_report",
        return_value={"test_report": True}
    ):
        result = run_pipeline(
            sample_dataframe,
            sample_config
        )

    assert isinstance(result, dict)
    assert "profile" in result
    assert "plan" in result
    assert "cleaned_df" in result
    assert "validation" in result
    assert "anomalies" in result
    assert "root_cause_result" in result
    assert "report" in result

    assert result["status"] == "passed"


def test_cleaning_and_validation_integration(
    sample_dataframe,
    sample_config
):
    with patch(
        "src.agent.build_report",
        return_value={}
    ):
        result = run_pipeline(
            sample_dataframe,
            sample_config
        )

    cleaned_df = result["cleaned_df"]

    assert isinstance(cleaned_df, pd.DataFrame)

    assert "customer_name" in cleaned_df.columns
    assert "quantity" in cleaned_df.columns

    assert result["validation"]["passed"] is True


def test_anomaly_detection_integration(
    sample_dataframe,
    sample_config
):
    with patch(
        "src.agent.build_report",
        return_value={}
    ):
        result = run_pipeline(
            sample_dataframe,
            sample_config
        )

    anomalies = result["anomalies"]["anomalies"]

    negative_anomalies = [
        item for item in anomalies
        if item["reason"] == "Negative value detected"
    ]

    assert len(negative_anomalies) >= 1
    assert negative_anomalies[0]["column"] == "quantity"


def test_root_cause_analysis_integration(
    sample_dataframe,
    sample_config
):
    with patch(
        "src.agent.build_report",
        return_value={}
    ):
        result = run_pipeline(
            sample_dataframe,
            sample_config
        )

    root_cause = result["root_cause_result"]

    assert isinstance(root_cause, dict)
    assert "summary" in root_cause
    assert "findings" in root_cause

    assert root_cause["summary"]["total_findings"] >= 1


def test_final_report_contains_root_cause_analysis(
    sample_dataframe,
    sample_config
):
    with patch(
        "src.agent.build_report",
        return_value={"test_report": True}
    ):
        result = run_pipeline(
            sample_dataframe,
            sample_config
        )

    report = result["report"]

    assert report["test_report"] is True
    assert "root_cause_analysis" in report

    assert (
        report["root_cause_analysis"]
        == result["root_cause_result"]
    )


def test_pipeline_uses_heuristic_plan_without_llm(
    sample_dataframe,
    sample_config
):
    with patch(
        "src.agent.build_report",
        return_value={}
    ):
        result = run_pipeline(
            sample_dataframe,
            sample_config
        )

    assert result["plan"]["normalize_column_names"] is True
    assert result["plan"]["numeric_columns"] == [
        "quantity",
        "price_per_unit",
        "total_spent"
    ]
