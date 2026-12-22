
import pandas as pd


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
