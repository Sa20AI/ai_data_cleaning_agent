
import pandas as pd
import pytest

from src.column_quality_agent import (
    analyze_column_quality,
    get_columns_needing_attention
)


def test_analyze_column_quality_returns_dataframe_and_summary():
    df = pd.DataFrame({
        "name": ["Alice", "Bob", "Charlie"],
        "amount": [100, 200, 300]
    })

    report, summary = analyze_column_quality(df)

    assert isinstance(report, pd.DataFrame)
    assert isinstance(summary, dict)

    assert summary["total_columns"] == 2
    assert "column_quality_score" in report.columns
    assert "quality_status" in report.columns


def test_healthy_columns_are_identified():
    df = pd.DataFrame({
        "name": ["Alice", "Bob", "Charlie"],
        "amount": [100, 200, 300]
    })

    report, summary = analyze_column_quality(df)

    assert summary["healthy_columns"] == 2
    assert summary["attention_columns"] == 0
    assert summary["critical_columns"] == 0


def test_columns_needing_attention_are_identified():
    df = pd.DataFrame({
        "name": ["Alice", "Bob", None, None],
        "amount": [100, 200, 300, 400]
    })

    report, summary = analyze_column_quality(df)

    attention = get_columns_needing_attention(report)

    assert isinstance(attention, pd.DataFrame)
    assert len(attention) >= 1
    assert summary["total_columns"] == 2


def test_empty_dataframe():
    df = pd.DataFrame()

    report, summary = analyze_column_quality(df)

    assert report.empty
    assert summary["total_columns"] == 0
    assert summary["healthy_columns"] == 0
    assert summary["attention_columns"] == 0
    assert summary["critical_columns"] == 0


def test_none_dataset_raises_error():
    with pytest.raises(ValueError):
        analyze_column_quality(None)


def test_invalid_input_raises_type_error():
    with pytest.raises(TypeError):
        analyze_column_quality(["Alice", "Bob"])


def test_get_columns_needing_attention_returns_only_flagged_columns():
    df = pd.DataFrame({
        "name": ["Alice", "Bob", None, None],
        "amount": [100, 200, 300, 400]
    })

    report, _ = analyze_column_quality(df)

    attention = get_columns_needing_attention(report)

    if not attention.empty:
        assert attention["needs_attention"].all()


def test_get_columns_needing_attention_handles_empty_report():
    result = get_columns_needing_attention(pd.DataFrame())

    assert isinstance(result, pd.DataFrame)
    assert result.empty
