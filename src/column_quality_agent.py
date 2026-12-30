
import pandas as pd

from src.quality_metrics import column_quality_report
from src.value_parsing import name_role


def analyze_column_quality(df, rules=None):

    if df is None:
        raise ValueError("Dataset cannot be None.")

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if df.empty or len(df.columns) == 0:
        return pd.DataFrame(), {
            "total_columns": 0,
            "healthy_columns": 0,
            "attention_columns": 0,
            "critical_columns": 0
        }

    # Generate the original column quality report.
    report = column_quality_report(df, rules or {})

    if isinstance(report, dict):
        report = pd.DataFrame.from_dict(
            report,
            orient="index"
        )
        report.index.name = "column"

    elif not isinstance(report, pd.DataFrame):
        report = pd.DataFrame(report)

    report = report.copy()

    # Standardise column names and remove percentage symbols.
    report.columns = [
        str(column)
        .strip()
        .lower()
        .replace("(%)", "")
        .replace("%", "")
        .replace(" ", "_")
        .strip("_")
        for column in report.columns
    ]

    # Identify the column-name field.
    if "column" not in report.columns:

        if "column_name" in report.columns:
            report = report.rename(
                columns={"column_name": "column"}
            )

        elif report.index.name in ("column", "column_name"):
            report = report.reset_index()

        elif len(report.columns) > 0:
            report = report.rename(
                columns={report.columns[0]: "column"}
            )

    # Convert available metrics to numeric values.
    metric_columns = [
        "completeness",
        "uniqueness",
        "validity",
        "consistency"
    ]

    for metric in metric_columns:

        if metric in report.columns:
            report[metric] = pd.to_numeric(
                report[metric],
                errors="coerce"
            )

    # Calculate quality score from available metrics.
    available_metrics = [
        metric
        for metric in metric_columns
        if metric in report.columns
    ]

    if available_metrics:

        scored = report[available_metrics].copy()
        # Repeated values are only a fault in a column meant to be unique.
        if {"uniqueness", "completeness"} <= set(scored.columns):
            scored.loc[
                report["column"].map(name_role) != "identifier", "uniqueness"
            ] = float("nan")
        report["column_quality_score"] = (
            scored
            .mean(axis=1)
            .round(2)
        )

    else:
        report["column_quality_score"] = None

    # Determine quality status.
    def get_status(score):

        if pd.isna(score):
            return "Not Assessed"

        if score >= 90:
            return "Healthy"

        if score >= 70:
            return "Needs Attention"

        return "Critical"

    report["quality_status"] = (
        report["column_quality_score"]
        .apply(get_status)
    )

    report["needs_attention"] = (
        report["quality_status"]
        .isin(["Needs Attention", "Critical"])
    )

    # Generate summary.
    summary = {
        "total_columns": int(len(report)),

        "healthy_columns": int(
            (report["quality_status"] == "Healthy").sum()
        ),

        "attention_columns": int(
            (report["quality_status"] == "Needs Attention").sum()
        ),

        "critical_columns": int(
            (report["quality_status"] == "Critical").sum()
        )
    }

    return report, summary


def get_columns_needing_attention(report):

    if report is None or report.empty:
        return pd.DataFrame()

    if "needs_attention" not in report.columns:
        return pd.DataFrame()

    return report[
        report["needs_attention"] == True
    ].copy()
