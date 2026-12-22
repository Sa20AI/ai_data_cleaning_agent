from __future__ import annotations
import pandas as pd


def validate_dataframe(original: pd.DataFrame, cleaned: pd.DataFrame, plan: dict) -> dict:
    errors = []
    warnings = []

    if cleaned.columns.duplicated().any():
        errors.append("Duplicate column names remain after cleaning.")

    # Cleaning should not unexpectedly increase row count.
    if len(cleaned) > len(original):
        errors.append("Cleaned row count increased unexpectedly.")

    if plan.get("drop_exact_duplicates", True) and cleaned.duplicated().any():
        errors.append("Exact duplicate rows remain.")

    # Detect newly introduced nulls from coercion. Report, don't silently accept.
    original_rows = len(original)
    for col in cleaned.columns:
        if col in original.columns:
            before = int(original[col].isna().sum())
            after = int(cleaned[col].isna().sum())
            if after > before:
                warnings.append(
                    f"Column '{col}' has {after-before} additional null(s); "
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
