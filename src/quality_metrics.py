import re
import pandas as pd


def _percentage(valid, total):
    if total == 0:
        return 100.0
    return round((valid / total) * 100, 2)


def calculate_quality_metrics(df, rules=None):
    """
    Calculate dataset quality across multiple dimensions.

    Optional rules:
    {
        "not_null_columns": ["customer_id"],
        "unique_columns": ["transaction_id"],
        "numeric_ranges": {
            "quantity": [1, 100],
            "price_per_unit": [0, 100000]
        },
        "allowed_values": {
            "payment_method": ["Cash", "Credit Card"]
        },
        "regex_patterns": {
            "email": r"^[^@]+@[^@]+\\.[^@]+$"
        }
    }
    """

    rules = rules or {}

    total_cells = df.size
    total_rows = len(df)

    if total_cells == 0:
        return {
            "quality_score": 0,
            "completeness": 0,
            "uniqueness": 0,
            "validity": 0,
            "consistency": 0,
            "accuracy": None,
            "missing_cells": 0,
            "duplicate_rows": 0,
            "validity_assessed": False,
            "consistency_assessed": False,
            "accuracy_assessed": False
        }

    # ------------------------------------------
    # 1. COMPLETENESS
    # ------------------------------------------

    missing_cells = int(df.isna().sum().sum())

    completeness = _percentage(
        total_cells - missing_cells,
        total_cells
    )

    # ------------------------------------------
    # 2. UNIQUENESS
    # ------------------------------------------

    duplicate_rows = int(df.duplicated().sum())

    uniqueness = _percentage(
        total_rows - duplicate_rows,
        total_rows
    )

    # ------------------------------------------
    # 3. VALIDITY
    # ------------------------------------------

    validity_checks = []

    # Required / non-null columns
    for column in rules.get("not_null_columns", []):

        if column in df.columns:

            validity_checks.append(
                int(df[column].notna().sum())
            )

    # Numeric range validation
    for column, bounds in rules.get(
        "numeric_ranges", {}
    ).items():

        if column not in df.columns:
            continue

        minimum, maximum = bounds

        numeric = pd.to_numeric(
            df[column],
            errors="coerce"
        )

        present = numeric.notna()

        valid = (
            present
            & (numeric >= minimum)
            & (numeric <= maximum)
        )

        validity_checks.append(int(valid.sum()))

    # Allowed category values
    for column, allowed in rules.get(
        "allowed_values", {}
    ).items():

        if column not in df.columns:
            continue

        present = df[column].notna()

        valid = (
            df[column]
            .isin(allowed)
            & present
        )

        validity_checks.append(int(valid.sum()))

    # Regex validation
    for column, pattern in rules.get(
        "regex_patterns", {}
    ).items():

        if column not in df.columns:
            continue

        present = df[column].notna()

        valid = df[column].astype("string").str.fullmatch(
            pattern,
            na=False
        )

        validity_checks.append(
            int((valid & present).sum())
        )

    validity_assessed = len(validity_checks) > 0

    if validity_assessed:
        validity_total = sum(validity_checks)

        validity_possible = 0

        # Each configured rule is evaluated across its column.
        for column in rules.get("not_null_columns", []):
            if column in df.columns:
                validity_possible += len(df)

        for rule_name in [
            "numeric_ranges",
            "allowed_values",
            "regex_patterns"
        ]:
            for column in rules.get(rule_name, {}):
                if column in df.columns:
                    validity_possible += len(df)

        validity = _percentage(
            validity_total,
            validity_possible
        )
    else:
        # No business rules supplied: do not claim
        # that the data has been genuinely validated.
        validity = None

    # ------------------------------------------
    # 4. CONSISTENCY
    # ------------------------------------------

    consistency_checks = []

    # Check whether values follow configured
    # canonical category mappings.
    for column, mapping in rules.get(
        "category_mappings", {}
    ).items():

        if column not in df.columns:
            continue

        present = df[column].notna()

        mapped_values = set(mapping.values())

        consistent = (
            df[column].isin(mapped_values)
            & present
        )

        consistency_checks.append(
            int(consistent.sum())
        )

    # Optional standard text rules
    for column in rules.get(
        "trimmed_text_columns", []
    ):

        if column not in df.columns:
            continue

        present = df[column].notna()

        values = df[column].astype("string")

        consistent = values.eq(
            values.str.strip()
        ).fillna(False)

        consistency_checks.append(
            int((consistent & present).sum())
        )

    consistency_assessed = len(consistency_checks) > 0

    if consistency_assessed:

        consistency_total = sum(consistency_checks)

        consistency_possible = 0

        for column in rules.get(
            "category_mappings", {}
        ):
            if column in df.columns:
                consistency_possible += int(
                    df[column].notna().sum()
                )

        for column in rules.get(
            "trimmed_text_columns", []
        ):
            if column in df.columns:
                consistency_possible += int(
                    df[column].notna().sum()
                )

        consistency = _percentage(
            consistency_total,
            consistency_possible
        )
    else:
        consistency = None

    # ------------------------------------------
    # 5. ACCURACY
    # ------------------------------------------

    # Accuracy requires trusted reference data.
    # It cannot be established from a dataset alone.
    accuracy = None
    accuracy_assessed = False

    # ------------------------------------------
    # 6. OVERALL QUALITY SCORE
    # ------------------------------------------

    # Only assessed dimensions contribute.
    dimensions = [
        (completeness, 0.30),
        (uniqueness, 0.20),
        (validity, 0.30),
        (consistency, 0.20)
    ]

    assessed = [
        (score, weight)
        for score, weight in dimensions
        if score is not None
    ]

    total_weight = sum(
        weight for _, weight in assessed
    )

    quality_score = (
        sum(
            score * weight
            for score, weight in assessed
        ) / total_weight
        if total_weight else 0
    )

    return {
        "quality_score": round(quality_score, 2),
        "completeness": completeness,
        "uniqueness": uniqueness,
        "validity": validity,
        "consistency": consistency,
        "accuracy": accuracy,
        "missing_cells": missing_cells,
        "duplicate_rows": duplicate_rows,
        "validity_assessed": validity_assessed,
        "consistency_assessed": consistency_assessed,
        "accuracy_assessed": accuracy_assessed
    }


# =====================================================
# COLUMN LEVEL QUALITY REPORT
# =====================================================

def column_quality_report(df, rules=None):

    rules = rules or {}

    records = []

    for column in df.columns:

        series = df[column]

        total = len(series)

        missing = int(series.isna().sum())

        completeness = _percentage(
            total - missing,
            total
        )

        unique_values = int(
            series.nunique(dropna=True)
        )

        uniqueness = _percentage(
            unique_values,
            total - missing
        ) if total > missing else 100.0

        # Rule-based validity
        validity_scores = []

        if column in rules.get(
            "numeric_ranges", {}
        ):

            minimum, maximum = rules[
                "numeric_ranges"
            ][column]

            numeric = pd.to_numeric(
                series,
                errors="coerce"
            )

            present = numeric.notna()

            valid = (
                present
                & (numeric >= minimum)
                & (numeric <= maximum)
            )

            if present.sum():
                validity_scores.append(
                    _percentage(
                        int(valid.sum()),
                        int(present.sum())
                    )
                )

        if column in rules.get(
            "allowed_values", {}
        ):

            present = series.notna()

            valid = series.isin(
                rules["allowed_values"][column]
            )

            if present.sum():
                validity_scores.append(
                    _percentage(
                        int((valid & present).sum()),
                        int(present.sum())
                    )
                )

        if validity_scores:
            validity = round(
                sum(validity_scores) / len(validity_scores),
                2
            )
        else:
            validity = None

        records.append({
            "Column": column,
            "Data Type": str(series.dtype),
            "Total Values": total,
            "Missing Values": missing,
            "Completeness (%)": completeness,
            "Unique Values": unique_values,
            "Uniqueness (%)": uniqueness,
            "Validity (%)": validity
        })

    return pd.DataFrame(records).sort_values(
        "Completeness (%)",
        ascending=True
    )


# =====================================================
# MISSING VALUE REPORT
# =====================================================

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
