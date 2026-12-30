
from __future__ import annotations

import pandas as pd

from .auto_clean import unique_names
from .quality_metrics import missing_mask


def validate_dataframe(
    original: pd.DataFrame,
    cleaned: pd.DataFrame,
    plan: dict,
    filled_rows=(),
) -> dict:
    """filled_rows: positions whose gaps were filled. Two of these can look the
    same without being the same record, so they are not called duplicates."""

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
        repeated = cleaned.duplicated()
        repeated.iloc[list(filled_rows)] = False
        if repeated.any():
            errors.append("Exact duplicate rows remain.")

    # Check newly introduced null values.
    # Only compare columns with unique names in both DataFrames.
    if not original_has_duplicate_columns and not cleaned_has_duplicate_columns:

        # Compare under the same names, or renamed columns would be skipped.
        original = original.copy()
        original.columns = unique_names(original.columns)

        for col in cleaned.columns:

            if col in original.columns:

                before = int(missing_mask(original[[col]]).to_numpy().sum())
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
