
import pandas as pd


def calculate_quality_metrics(df):

    total_cells = df.size

    if total_cells == 0:
        return {
            "quality_score": 0,
            "completeness": 0,
            "uniqueness": 0,
            "validity": 0
        }

    # 1. Completeness
    missing_cells = int(df.isna().sum().sum())

    completeness = (
        (total_cells - missing_cells)
        / total_cells
    ) * 100

    # 2. Uniqueness
    duplicate_rows = int(df.duplicated().sum())

    uniqueness = (
        (len(df) - duplicate_rows)
        / len(df)
    ) * 100 if len(df) else 0

    # 3. Validity
    # Initial generic measure:
    # percentage of non-missing cells.
    # Replace with explicit business rules as the project grows.
    validity = completeness

    # 4. Overall score
    quality_score = (
        completeness * 0.4
        + uniqueness * 0.3
        + validity * 0.3
    )

    return {
        "quality_score": round(quality_score, 2),
        "completeness": round(completeness, 2),
        "uniqueness": round(uniqueness, 2),
        "validity": round(validity, 2),
        "missing_cells": missing_cells,
        "duplicate_rows": duplicate_rows
    }


def missing_value_report(df):

    report = pd.DataFrame({
        "Column": df.columns,
        "Missing Values": df.isna().sum().values,
        "Missing Percentage": (
            df.isna().mean().values * 100
        ).round(2)
    })

    return report.sort_values(
        "Missing Percentage",
        ascending=False
    )
