
from __future__ import annotations

import pandas as pd


def validate_dataframe(
    original: pd.DataFrame,
    cleaned: pd.DataFrame,
    plan: dict
) -> dict:

    errors = []
    warnings = []

    # Check duplicate column names
    original_has_duplicate_columns = original.columns.duplicated().any()
    cleaned_has_duplicate_columns = cleaned.columns.duplicated().any()

    if cleaned_has_duplicate_columns:
        errors.append("Duplicate column names remain after cleaning.")

    # Check row count
    if len(cleaned) > len(original):
        errors.append("Cleaned row count increased unexpectedly.")

    # Check duplicate rows
    if plan.get("drop_exact_duplicates", True):
        if cleaned.duplicated().any():
            errors.append("Exact duplicate rows remain.")

    # Check newly introduced null values.
    # Only compare columns with unique names in both DataFrames.
    if not original_has_duplicate_columns and not cleaned_has_duplicate_columns:

        for col in cleaned.columns:

            if col in original.columns:

                before = int(original[col].isna().sum())
                after = int(cleaned[col].isna().sum())

                if after > before:
                    warnings.append(
                        f"Column '{col}' has {after - before} additional null(s); "
                        "check failed type/date conversions."
                    )

    return {
        "passed": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "original_rows": int(len(original)),
        "cleaned_rows": int(len(cleaned)),
        "original_columns": int(len(original.columns)),
        "cleaned_columns": int(len(cleaned.columns))
    }
