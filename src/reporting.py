
from datetime import datetime, timezone


def build_report(
    profile,
    plan,
    validation,
    repair_round,
    anomalies=None
):

    return {
        "created_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),

        "input_rows": profile["rows"],

        "input_columns": profile["columns"],

        "duplicate_rows_detected":
            profile["exact_duplicate_rows"],

        "validation": validation,

        "anomaly_detection": anomalies or {
            "total_anomalies": 0,
            "anomalies": []
        },

        "plan": plan,

        "repair_rounds": repair_round,

        "status": (
            "passed"
            if validation["passed"]
            else "needs_review"
        )
    }
