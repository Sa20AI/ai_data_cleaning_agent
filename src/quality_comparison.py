
import pandas as pd

from src.auto_clean import unique_names
from src.quality_metrics import calculate_quality_metrics, missing_mask


def compare_quality(
    original_df,
    cleaned_df,
    quality_rules=None,
    distinct_rows=(),
):
    """
    Compare original and cleaned datasets.

    Returns:
        {
            before: quality metrics,
            after: quality metrics,
            changes: dimension-wise differences,
            improvement: overall score difference,
            summary: textual assessment
        }
    """

    quality_rules = quality_rules or {}

    # Renaming a header is not the same as adding or removing a column.
    original_df = original_df.copy()
    original_df.columns = unique_names(original_df.columns)

    before = calculate_quality_metrics(
        original_df,
        quality_rules
    )

    after = calculate_quality_metrics(
        cleaned_df,
        quality_rules,
        distinct_rows,
    )

    dimensions = [
        "completeness",
        "uniqueness",
        "validity",
        "consistency"
    ]

    changes = {}

    for dimension in dimensions:

        old_score = before.get(dimension)
        new_score = after.get(dimension)

        if old_score is None or new_score is None:
            changes[dimension] = None
        else:
            changes[dimension] = round(
                new_score - old_score,
                2
            )

    overall_improvement = round(
        after["quality_score"]
        - before["quality_score"],
        2
    )

    # Compare schema and dataset size.
    original_columns = set(original_df.columns)
    cleaned_columns = set(cleaned_df.columns)

    removed_columns = sorted(
        original_columns - cleaned_columns
    )

    added_columns = sorted(
        cleaned_columns - original_columns
    )

    removed_rows = max(
        0,
        len(original_df) - len(cleaned_df)
    )

    introduced_missing_values = 0

    common_columns = [
        column
        for column in original_df.columns
        if column in cleaned_df.columns
    ]

    for column in common_columns:

        old_missing = int(
            missing_mask(original_df[[column]]).to_numpy().sum()
        )

        new_missing = int(
            missing_mask(cleaned_df[[column]]).to_numpy().sum()
        )

        introduced_missing_values += max(
            0,
            new_missing - old_missing
        )

    # Identify metric regressions.
    regressions = []

    for dimension, difference in changes.items():

        if difference is not None and difference < 0:
            regressions.append({
                "dimension": dimension,
                "decline": abs(difference)
            })

    if overall_improvement > 0:
        summary = (
            "Overall data quality improved after cleaning."
        )
    elif overall_improvement < 0:
        summary = (
            "Overall data quality declined after cleaning. "
            "Review the cleaning transformations."
        )
    else:
        summary = (
            "Overall data quality score remained unchanged."
        )

    return {
        "before": before,
        "after": after,
        "changes": changes,
        "overall_improvement": overall_improvement,
        "removed_rows": removed_rows,
        "removed_columns": removed_columns,
        "added_columns": added_columns,
        "introduced_missing_values": introduced_missing_values,
        "regressions": regressions,
        "summary": summary
    }


def comparison_table(comparison):

    rows = []

    for dimension, difference in comparison["changes"].items():

        before = comparison["before"].get(dimension)
        after = comparison["after"].get(dimension)

        rows.append({
            "Quality Dimension": dimension.title(),
            "Before Cleaning": (
                before if before is not None else "Not assessed"
            ),
            "After Cleaning": (
                after if after is not None else "Not assessed"
            ),
            "Change": (
                difference if difference is not None
                else "Not assessed"
            )
        })

    return pd.DataFrame(rows)
