
import pandas as pd

from src.validation import validate_dataframe


def test_validation_passes_for_clean_data():
    original = pd.DataFrame({
        "name": ["Alice", "Bob", "Charlie"],
        "amount": [100, 200, 300]
    })

    cleaned = original.copy()

    plan = {
        "drop_exact_duplicates": True
    }

    result = validate_dataframe(original, cleaned, plan)

    assert result["passed"] is True
    assert result["errors"] == []
    assert result["warnings"] == []


def test_detect_duplicate_column_names():
    original = pd.DataFrame({
        "name": ["Alice"],
        "amount": [100]
    })

    cleaned = pd.DataFrame(
        [["Alice", 100]],
        columns=["name", "name"]
    )

    result = validate_dataframe(original, cleaned, {})

    assert result["passed"] is False
    assert "Duplicate column names remain after cleaning." in result["errors"]


def test_detect_increased_row_count():
    original = pd.DataFrame({
        "name": ["Alice", "Bob"]
    })

    cleaned = pd.DataFrame({
        "name": ["Alice", "Bob", "Charlie"]
    })

    result = validate_dataframe(original, cleaned, {})

    assert result["passed"] is False
    assert "Cleaned row count increased unexpectedly." in result["errors"]


def test_detect_remaining_duplicates():
    original = pd.DataFrame({
        "name": ["Alice", "Bob", "Charlie"]
    })

    cleaned = pd.DataFrame({
        "name": ["Alice", "Bob", "Alice"]
    })

    plan = {
        "drop_exact_duplicates": True
    }

    result = validate_dataframe(original, cleaned, plan)

    assert result["passed"] is False
    assert "Exact duplicate rows remain." in result["errors"]


def test_detect_newly_introduced_nulls():
    original = pd.DataFrame({
        "name": ["Alice", "Bob", "Charlie"],
        "amount": [100, 200, 300]
    })

    cleaned = pd.DataFrame({
        "name": ["Alice", "Bob", "Charlie"],
        "amount": [100, None, 300]
    })

    result = validate_dataframe(original, cleaned, {})

    assert result["passed"] is True
    assert len(result["warnings"]) == 1
    assert "Column 'amount' has 1 additional null(s)" in result["warnings"][0]


def test_validation_report_contains_row_and_column_counts():
    original = pd.DataFrame({
        "name": ["Alice", "Bob"],
        "amount": [100, 200]
    })

    cleaned = original.copy()

    result = validate_dataframe(original, cleaned, {})

    assert result["original_rows"] == 2
    assert result["cleaned_rows"] == 2
    assert result["original_columns"] == 2
    assert result["cleaned_columns"] == 2
