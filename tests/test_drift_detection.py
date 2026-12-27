
import pandas as pd
import pytest

from src.drift_detection import (
    create_baseline,
    load_baseline,
    detect_drift
)


@pytest.fixture
def baseline_df():
    return pd.DataFrame({
        "quantity": [1, 2, 3, 4, 5, 6],
        "price": [10, 20, 30, 40, 50, 60],
        "category": [
            "A", "A", "A", "B", "B", "B"
        ],
        "region": [
            "North", "South", "North",
            "South", "North", "South"
        ]
    })


@pytest.fixture
def baseline(baseline_df, tmp_path):
    return create_baseline(
        baseline_df,
        "test_dataset",
        tmp_path
    )


def test_create_baseline(baseline_df, tmp_path):
    result = create_baseline(
        baseline_df,
        "test_dataset",
        tmp_path
    )

    assert result["dataset_name"] == "test_dataset"
    assert result["row_count"] == 6
    assert result["column_count"] == 4
    assert "quantity" in result["columns"]
    assert "category" in result["columns"]

    assert (
        tmp_path / "test_dataset_baseline.json"
    ).exists()


def test_load_baseline(baseline_df, tmp_path):
    create_baseline(
        baseline_df,
        "test_dataset",
        tmp_path
    )

    result = load_baseline(
        "test_dataset",
        tmp_path
    )

    assert result["dataset_name"] == "test_dataset"
    assert result["row_count"] == 6


def test_load_missing_baseline(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_baseline(
            "missing_dataset",
            tmp_path
        )


def test_no_significant_drift(baseline_df, baseline):
    result = detect_drift(
        baseline_df.copy(),
        baseline
    )

    assert result["drift_detected"] is False
    assert result["total_drift_issues"] == 0
    assert result["overall_status"] == "No Significant Drift"


def test_numeric_mean_drift(baseline):
    current_df = pd.DataFrame({
        "quantity": [100, 200, 300, 400, 500, 600],
        "price": [10, 20, 30, 40, 50, 60],
        "category": [
            "A", "A", "A", "B", "B", "B"
        ],
        "region": [
            "North", "South", "North",
            "South", "North", "South"
        ]
    })

    result = detect_drift(
        current_df,
        baseline
    )

    mean_drift = [
        item for item in result["drift_results"]
        if (
            item["column"] == "quantity"
            and item["drift_type"] == "Mean shift"
        )
    ]

    assert len(mean_drift) == 1
    assert mean_drift[0]["severity"] == "High"


def test_categorical_distribution_drift(baseline):
    current_df = pd.DataFrame({
        "quantity": [1, 2, 3, 4, 5, 6],
        "price": [10, 20, 30, 40, 50, 60],
        "category": [
            "A", "A", "A", "A", "A", "A"
        ],
        "region": [
            "North", "South", "North",
            "South", "North", "South"
        ]
    })

    result = detect_drift(
        current_df,
        baseline
    )

    category_drift = [
        item for item in result["drift_results"]
        if (
            item["column"] == "category"
            and item["drift_type"] == "Category frequency change"
        )
    ]

    assert len(category_drift) > 0


def test_missing_value_drift(baseline):
    current_df = pd.DataFrame({
        "quantity": [1, None, None, None, 5, 6],
        "price": [10, 20, 30, 40, 50, 60],
        "category": [
            "A", "A", "A", "B", "B", "B"
        ],
        "region": [
            "North", "South", "North",
            "South", "North", "South"
        ]
    })

    result = detect_drift(
        current_df,
        baseline
    )

    missing_drift = [
        item for item in result["drift_results"]
        if item["drift_type"] == "Missing value change"
    ]

    assert len(missing_drift) > 0
    assert missing_drift[0]["column"] == "quantity"


def test_added_and_removed_columns(baseline):
    current_df = pd.DataFrame({
        "quantity": [1, 2, 3, 4, 5, 6],
        "price": [10, 20, 30, 40, 50, 60],
        "category": [
            "A", "A", "A", "B", "B", "B"
        ],
        "new_column": [1, 2, 3, 4, 5, 6]
    })

    result = detect_drift(
        current_df,
        baseline
    )

    assert "new_column" in result["added_columns"]
    assert "region" in result["removed_columns"]
    assert result["drift_detected"] is True


def test_empty_dataframe_rejected(tmp_path):
    with pytest.raises(ValueError):
        create_baseline(
            pd.DataFrame(),
            "empty_dataset",
            tmp_path
        )


def test_duplicate_columns_rejected():
    df = pd.DataFrame(
        [[1, 2]],
        columns=["value", "value"]
    )

    with pytest.raises(ValueError):
        create_baseline(
            df,
            "duplicate_dataset"
        )


def test_invalid_dataframe_rejected(baseline):
    with pytest.raises(TypeError):
        detect_drift(
            ["not", "a", "dataframe"],
            baseline
        )


def test_invalid_baseline_rejected():
    df = pd.DataFrame({
        "quantity": [1, 2, 3]
    })

    with pytest.raises(TypeError):
        detect_drift(
            df,
            "invalid baseline"
        )
