"""Human review of flagged values, and applying what the reviewer decided."""

import pandas as pd

from .issue_prioritization import calculate_priority_score


PENDING = "Pending"
KEEP = "Keep"
CLEAR = "Clear values"
REMOVE = "Remove rows"
DECISIONS = [PENDING, KEEP, CLEAR, REMOVE]

_SEVERITY = {"Critical": 0, "High": 1, "Medium": 2, "Low": 3}


def create_review_queue(anomalies):

    records = []

    for anomaly in anomalies.get("anomalies", []):

        records.append({
            "row": anomaly["row"],
            "column": anomaly["column"],
            "value": anomaly["value"],
            "reason": anomaly["reason"],
            "severity": anomaly["severity"],
            "decision": "Pending",
            "reviewer_comment": ""
        })

    return pd.DataFrame(records)


def update_decision(
    review_df,
    anomaly_index,
    decision,
    comment=""
):

    if decision not in [
        "Approved",
        "Rejected",
        "Investigate"
    ]:
        raise ValueError("Invalid review decision")

    review_df = review_df.copy()

    review_df.loc[
        anomaly_index, "decision"
    ] = decision

    review_df.loc[
        anomaly_index, "reviewer_comment"
    ] = comment

    return review_df


def group_anomalies(anomalies) -> pd.DataFrame:
    """One line per kind of problem, however many rows it affects."""
    columns = ["column", "reason", "severity", "count", "priority", "examples", "decision"]
    items = pd.DataFrame(anomalies.get("anomalies", []))
    if items.empty:
        return pd.DataFrame(columns=columns)

    def three_examples(values):
        shown = [f"{v:g}" if isinstance(v, float) else str(v) for v in values.head(50)]
        return ", ".join(list(dict.fromkeys(shown))[:3])

    groups = (
        items.groupby(["column", "reason", "severity"], sort=False)["value"]
        .agg(count="size", examples=three_examples)
        .reset_index()
    )
    groups["decision"] = PENDING
    groups["priority"] = [
        calculate_priority_score(severity, count)
        for severity, count in zip(groups["severity"], groups["count"])
    ]
    order = groups["severity"].map(_SEVERITY).fillna(9)
    return (
        groups.assign(_order=order)
        .sort_values(["_order", "count"], ascending=[True, False], kind="stable")
        .drop(columns="_order").reset_index(drop=True)[columns]
    )


def apply_decisions(cleaned_df, anomalies, groups):
    """Return the dataset with the reviewer's decisions carried out."""
    if (groups["decision"] == PENDING).any():
        raise ValueError("Some groups are still pending a decision.")

    result = cleaned_df.copy()
    chosen = {(g["column"], g["reason"]): g["decision"] for _, g in groups.iterrows()}
    clear, remove = {}, set()

    for item in anomalies.get("anomalies", []):
        decision = chosen.get((item["column"], item["reason"]), KEEP)
        if decision == CLEAR:
            clear.setdefault(item["column"], []).append(item["row"])
        elif decision == REMOVE:
            remove.add(item["row"])

    for column, rows in clear.items():
        result.loc[rows, column] = None
    result = result.drop(index=list(remove)).reset_index(drop=True)

    return result, {
        "values_cleared": sum(len(set(rows)) for rows in clear.values()),
        "rows_removed": len(remove),
    }
