
import pandas as pd

from src.quality_metrics import (
    calculate_quality_metrics,
    missing_value_report
)


def test_quality_metrics_on_complete_data():
    df = pd.DataFrame({
        "name": ["Alice", "Bob", "Charlie"],
        "amount": [100, 200, 300]
    })

    result = calculate_quality_metrics(df)

    assert result["completeness"] == 100
    assert result["uniqueness"] == 100

    # Validity is not assessed when no validation rules are supplied.
    assert result["validity"] is None

    assert result["quality_score"] == 100


def test_quality_metrics_with_missing_values():
    df = pd.DataFrame({
        "name": ["Alice", "Bob", None],
        "amount": [100, None, 300]
    })

    result = calculate_quality_metrics(df)

    assert result["completeness"] < 100
    assert result["missing_cells"] == 2


def test_quality_metrics_with_duplicates():
    df = pd.DataFrame({
        "name": ["Alice", "Bob", "Alice"],
        "amount": [100, 200, 100]
    })

    result = calculate_quality_metrics(df)

    assert result["uniqueness"] < 100
    assert result["duplicate_rows"] == 1


def test_empty_dataframe():
    df = pd.DataFrame()

    result = calculate_quality_metrics(df)

    assert result["quality_score"] == 0
    assert result["completeness"] == 0
    assert result["uniqueness"] == 0
    assert result["validity"] == 0


def test_missing_value_report():
    df = pd.DataFrame({
        "name": ["Alice", None, "Charlie"],
        "amount": [100, None, 300]
    })

    result = missing_value_report(df)

    assert isinstance(result, pd.DataFrame)
    assert "Column" in result.columns
    assert "Missing Values" in result.columns
    assert "Missing Percentage" in result.columns

    name_row = result[result["Column"] == "name"]
    amount_row = result[result["Column"] == "amount"]

    assert name_row.iloc[0]["Missing Values"] == 1
    assert amount_row.iloc[0]["Missing Values"] == 1
