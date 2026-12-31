
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from .value_parsing import name_role


PROJECT_ROOT = Path(__file__).resolve().parent.parent
BASELINE_DIR = Path(os.getenv("AI_CLEANER_BASELINE_DIR") or PROJECT_ROOT / "data" / "baselines")

# Rarer values cannot change enough to be reported, and in a large table they
# include names, emails and IDs, which do not belong in a baseline.
RAREST_KEPT = 0.01
PERSONAL = {"person_name", "email", "phone", "identifier"}


def _is_comparable(column, series) -> bool:
    """New IDs and dates are expected in every file, so they are not drift."""
    return name_role(column) not in PERSONAL and not pd.api.types.is_datetime64_any_dtype(series)


def _get_severity(change: float) -> str:
    """Classify drift based on percentage change."""

    if change >= 50:
        return "High"

    if change >= 20:
        return "Medium"

    return "Low"


def _numeric_profile(series: pd.Series) -> dict[str, Any]:
    """Generate statistics for a numerical column."""

    values = pd.to_numeric(
        series,
        errors="coerce"
    ).dropna()

    if values.empty:
        return {
            "mean": None,
            "std": None,
            "min": None,
            "max": None,
            "median": None
        }

    return {
        "mean": float(values.mean()),
        "std": float(values.std()) if len(values) > 1 else 0.0,
        "min": float(values.min()),
        "max": float(values.max()),
        "median": float(values.median())
    }


def _categorical_profile(series: pd.Series) -> dict[str, float]:
    """Generate normalized category frequencies."""

    values = series.dropna().astype(str)

    if values.empty:
        return {}

    frequencies = values.value_counts(normalize=True)

    return {
        str(category): float(frequency)
        for category, frequency in frequencies.items()
    }


def create_baseline(
    df: pd.DataFrame,
    dataset_name: str,
    baseline_dir: str | Path = BASELINE_DIR
) -> dict[str, Any]:
    """
    Create and save a baseline profile from a cleaned dataset.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if df.empty:
        raise ValueError("Cannot create a baseline from an empty dataset.")

    if not dataset_name or not dataset_name.strip():
        raise ValueError("Dataset name cannot be empty.")

    if not df.columns.is_unique:
        raise ValueError("Dataset contains duplicate column names.")

    columns = {}

    for column in df.columns:

        series = df[column]

        column_profile = {
            "dtype": str(series.dtype),
            "null_pct": round(
                float(series.isna().mean() * 100),
                2
            ),
            "unique_count": int(
                series.nunique(dropna=True)
            )
        }

        if pd.api.types.is_numeric_dtype(series):

            column_profile["column_type"] = "numeric"

            column_profile["statistics"] = _numeric_profile(
                series
            )

        else:

            column_profile["column_type"] = "categorical"

            column_profile["frequencies"] = {
                category: frequency
                for category, frequency in _categorical_profile(series).items()
                if frequency >= RAREST_KEPT and _is_comparable(column, series)
            }

        columns[str(column)] = column_profile

    baseline = {
        "dataset_name": dataset_name,
        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "row_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "columns": columns
    }

    output_dir = Path(baseline_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    baseline_file = output_dir / f"{dataset_name}_baseline.json"

    baseline_file.write_text(
        json.dumps(
            baseline,
            indent=2,
            default=str
        ),
        encoding="utf-8"
    )

    return baseline


def load_baseline(
    dataset_name: str,
    baseline_dir: str | Path = BASELINE_DIR
) -> dict[str, Any]:
    """Load a previously saved baseline."""

    baseline_file = (
        Path(baseline_dir)
        / f"{dataset_name}_baseline.json"
    )

    if not baseline_file.exists():
        raise FileNotFoundError(
            f"No baseline found for dataset: {dataset_name}"
        )

    with baseline_file.open(
        "r",
        encoding="utf-8"
    ) as file:

        baseline = json.load(file)

    return baseline


def detect_drift(
    current_df: pd.DataFrame,
    baseline: dict[str, Any]
) -> dict[str, Any]:
    """
    Compare a new dataset with a saved baseline.
    """

    if not isinstance(current_df, pd.DataFrame):
        raise TypeError("Current dataset must be a DataFrame.")

    if current_df.empty:
        raise ValueError("Current dataset is empty.")

    if not current_df.columns.is_unique:
        raise ValueError("Current dataset has duplicate column names.")

    if not isinstance(baseline, dict):
        raise TypeError("Baseline must be a dictionary.")

    baseline_columns = baseline.get("columns", {})

    if not isinstance(baseline_columns, dict):
        raise ValueError("Baseline column information is invalid.")

    current_columns = set(
        map(str, current_df.columns)
    )

    baseline_column_names = set(
        baseline_columns.keys()
    )

    added_columns = sorted(
        current_columns - baseline_column_names
    )

    removed_columns = sorted(
        baseline_column_names - current_columns
    )

    results = []

    for column in sorted(
        current_columns & baseline_column_names
    ):

        series = current_df[column]
        reference = baseline_columns[column]

        # ---------------------------------------------
        # DATA TYPE DRIFT
        # ---------------------------------------------

        current_type = (
            "numeric"
            if pd.api.types.is_numeric_dtype(series)
            else "categorical"
        )

        baseline_type = reference.get("column_type")

        if current_type != baseline_type:

            results.append({
                "column": column,
                "drift_type": "Data type change",
                "baseline_value": baseline_type,
                "current_value": current_type,
                "change_pct": 100.0,
                "severity": "High"
            })

            continue

        # ---------------------------------------------
        # MISSING VALUE DRIFT
        # ---------------------------------------------

        baseline_null = float(
            reference.get("null_pct", 0)
        )

        current_null = float(
            series.isna().mean() * 100
        )

        null_change = abs(
            current_null - baseline_null
        )

        if null_change >= 5:

            results.append({
                "column": column,
                "drift_type": "Missing value change",
                "baseline_value": baseline_null,
                "current_value": round(current_null, 2),
                "change_pct": round(null_change, 2),
                "severity": _get_severity(null_change)
            })

        # ---------------------------------------------
        # NUMERICAL DISTRIBUTION DRIFT
        # ---------------------------------------------

        if current_type == "numeric":

            baseline_stats = reference.get(
                "statistics", {}
            )

            current_stats = _numeric_profile(
                series
            )

            baseline_mean = baseline_stats.get("mean")
            current_mean = current_stats.get("mean")

            if (
                baseline_mean is not None
                and current_mean is not None
                and _is_comparable(column, series)
            ):

                denominator = max(
                    abs(baseline_mean),
                    1e-9
                )

                mean_change = (
                    abs(current_mean - baseline_mean)
                    / denominator
                ) * 100

                if mean_change >= 20:

                    results.append({
                        "column": column,
                        "drift_type": "Mean shift",
                        "baseline_value": round(
                            baseline_mean, 2
                        ),
                        "current_value": round(
                            current_mean, 2
                        ),
                        "change_pct": round(
                            mean_change, 2
                        ),
                        "severity": _get_severity(
                            mean_change
                        )
                    })

        # ---------------------------------------------
        # CATEGORICAL DISTRIBUTION DRIFT
        # ---------------------------------------------

        else:

            baseline_freq = reference.get(
                "frequencies", {}
            )

            # Nothing was kept to compare with, as in a column of names.
            if not baseline_freq or not _is_comparable(column, series):
                continue

            current_freq = _categorical_profile(
                series
            )

            all_categories = (
                set(baseline_freq)
                | set(current_freq)
            )

            for category in sorted(all_categories):

                old_frequency = float(
                    baseline_freq.get(category, 0)
                )

                new_frequency = float(
                    current_freq.get(category, 0)
                )

                change = abs(
                    new_frequency - old_frequency
                ) * 100

                if change >= 10:

                    results.append({
                        "column": column,
                        "drift_type": "Category frequency change",
                        "category": category,
                        "baseline_value": round(
                            old_frequency * 100, 2
                        ),
                        "current_value": round(
                            new_frequency * 100, 2
                        ),
                        "change_pct": round(
                            change, 2
                        ),
                        "severity": _get_severity(
                            change
                        )
                    })

    # ---------------------------------------------
    # OVERALL DRIFT SUMMARY
    # ---------------------------------------------

    severity_counts = {
        "High": 0,
        "Medium": 0,
        "Low": 0
    }

    for result in results:

        severity = result["severity"]

        severity_counts[severity] += 1

    if severity_counts["High"] > 0:
        overall_status = "High Drift"

    elif severity_counts["Medium"] > 0:
        overall_status = "Medium Drift"

    elif results:
        overall_status = "Low Drift"

    else:
        overall_status = "No Significant Drift"

    return {
        "dataset_name": baseline.get("dataset_name"),
        "baseline_rows": baseline.get("row_count"),
        "current_rows": int(len(current_df)),
        "baseline_columns": len(baseline_columns),
        "current_columns": int(len(current_df.columns)),
        "added_columns": added_columns,
        "removed_columns": removed_columns,
        "total_drift_issues": len(results),
        "severity_counts": severity_counts,
        "overall_status": overall_status,
        "drift_detected": bool(results or added_columns or removed_columns),
        "drift_results": results
    }
