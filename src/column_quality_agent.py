
import pandas as pd

from src.quality_metrics import column_quality_report


def analyze_column_quality(df, rules=None):
    """
    Analyse individual columns using the existing
    column_quality_report() function.

    Returns:
        report: DataFrame containing column-level metrics.
        summary: Overall summary of column quality.
    """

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

    # Get the existing column-level quality report.
    report = column_quality_report(df, rules or {})

    # Support either a DataFrame or a dictionary of column reports.
    if isinstance(report, dict):
        report = pd.DataFrame.from_dict(report, orient="index")
        report.index.name = "column"

    elif not isinstance(report, pd.DataFrame):
        report = pd.DataFrame(report)

    report = report.copy()

    # Make the column name available as a normal column.
    if report.index.name in ("column", "column_name"):
        report = report.reset_index()

    # Standardise common column-name variations.
    report.columns = [
        str(column).strip().lower().replace(" ", "_")
        for column in report.columns
    ]

    # Identify the column-name field.
    if "column" not in report.columns:
        if "column_name" in report.columns:
            report = report.rename(
                columns={"column_name": "column"}
            )
        elif len(report.columns) > 0:
            report = report.rename(
                columns={report.columns[0]: "column"}
            )

    # Convert available quality percentages to numeric values.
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

    # Calculate a column quality score using available metrics.
    available_metrics = [
        metric for metric in metric_columns
        if metric in report.columns
    ]

    if available_metrics:
        report["column_quality_score"] = (
            report[available_metrics].mean(axis=1)
        ).round(2)
    else:
        report["column_quality_score"] = None

    def get_status(score):
        if pd.isna(score):
            return "Not Assessed"
        if score >= 90:
            return "Healthy"
        if score >= 70:
            return "Needs Attention"
        return "Critical"

    report["quality_status"] = report[
        "column_quality_score"
    ].apply(get_status)

    report["needs_attention"] = report[
        "quality_status"
    ].isin(["Needs Attention", "Critical"])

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
    """
    Return only columns that need attention.
    """

    if report is None or report.empty:
        return pd.DataFrame()

    if "needs_attention" not in report.columns:
        return pd.DataFrame()

    return report[
        report["needs_attention"] == True
    ].copy()
