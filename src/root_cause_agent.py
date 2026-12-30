
import pandas as pd
from collections import Counter


def analyze_root_causes(df, anomaly_result):
    """
    Analyse detected anomalies and identify possible root causes.

    Parameters:
        df: Dataset being analysed.
        anomaly_result: Output returned by detect_anomalies().

    Returns:
        Dictionary containing root-cause findings and summary.
    """

    if df is None or not isinstance(df, pd.DataFrame):
        raise ValueError("A valid pandas DataFrame is required.")

    if not isinstance(anomaly_result, dict):
        raise ValueError("Anomaly result must be a dictionary.")

    anomalies = anomaly_result.get("anomalies", [])

    if not isinstance(anomalies, list):
        anomalies = []

    findings = []

    for anomaly in anomalies:

        column = anomaly.get("column", "Unknown")
        reason = anomaly.get("reason", "Unknown issue")
        severity = anomaly.get("severity", "Medium")
        row = anomaly.get("row")
        value = anomaly.get("value")

        possible_cause = "Further investigation required"
        recommended_action = "Review the affected records."

        reason_lower = str(reason).lower()

        if "negative" in reason_lower:

            possible_cause = (
                "Negative values may have resulted from "
                "incorrect data entry, refund transactions, "
                "or an incorrect business rule."
            )

            recommended_action = (
                "Check the original transaction and confirm "
                "whether negative values are permitted."
            )

        elif "outlier" in reason_lower:

            possible_cause = (
                "The value differs significantly from the "
                "statistical distribution of the column."
            )

            recommended_action = (
                "Verify the source record and investigate "
                "whether the value is genuine or an entry error."
            )

        elif "mismatch" in reason_lower:

            possible_cause = (
                "Quantity, unit price, and total amount "
                "may have been entered or calculated inconsistently."
            )

            recommended_action = (
                "Recalculate quantity multiplied by unit price "
                "and compare it with the recorded total."
            )

        elif "does not equal" in reason_lower:

            possible_cause = (
                "One of the numbers in this calculation was probably "
                "entered or exported incorrectly."
            )

            recommended_action = (
                "Recalculate the result and check which number is wrong."
            )

        elif "email" in reason_lower:

            possible_cause = "The address was mistyped or cut short."

            recommended_action = "Ask for the correct address, or clear it."

        elif "future" in reason_lower:

            possible_cause = (
                "The day and month may be swapped, or the year mistyped."
            )

            recommended_action = "Check the date against the source record."

        elif "plausible range" in reason_lower:

            possible_cause = (
                "The value is outside what is possible for this column. "
                "It may be a typing error or use a different unit."
            )

            recommended_action = "Check the unit and the source record."

        elif "more than once" in reason_lower:

            possible_cause = (
                "The same record was entered twice with different details, "
                "or an identifier was reused."
            )

            recommended_action = (
                "Compare the rows sharing the identifier and keep the right one."
            )

        elif "missing" in reason_lower:

            possible_cause = (
                "The source system may not have captured "
                "the value, or the field may have been left blank."
            )

            recommended_action = (
                "Check the original source and determine "
                "whether the missing value can be recovered."
            )

        elif "duplicate" in reason_lower:

            possible_cause = (
                "The same record may have been imported or "
                "submitted more than once."
            )

            recommended_action = (
                "Compare the records and verify whether "
                "they represent separate transactions."
            )

        findings.append({
            "row": row,
            "column": column,
            "value": value,
            "issue": reason,
            "severity": severity,
            "possible_root_cause": possible_cause,
            "recommended_action": recommended_action
        })

    # Summarise findings by affected column.
    column_counts = Counter(
        item["column"] for item in findings
    )

    # Summarise findings by issue type.
    issue_counts = Counter(
        item["issue"] for item in findings
    )

    # Summarise findings by severity.
    severity_counts = Counter(
        item["severity"] for item in findings
    )

    summary = {
        "total_findings": len(findings),
        "affected_columns": len(column_counts),
        "findings_by_column": dict(column_counts),
        "findings_by_issue": dict(issue_counts),
        "findings_by_severity": dict(severity_counts)
    }

    return {
        "summary": summary,
        "findings": findings
    }


def root_cause_report(root_cause_result):
    """
    Convert root-cause findings into a pandas DataFrame.
    """

    findings = root_cause_result.get("findings", [])

    if not findings:
        return pd.DataFrame()

    return pd.DataFrame(findings)
