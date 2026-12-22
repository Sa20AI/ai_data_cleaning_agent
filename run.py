
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from src.connectors import load_source, save_outputs
from src.agent import run_pipeline


def main():

    load_dotenv()

    config_path = Path("config.json")

    if not config_path.exists():
        raise FileNotFoundError("config.json not found!")

    config = json.loads(
        config_path.read_text(encoding="utf-8")
    )

    print("\n================================")
    print(" AI DATA CLEANING AGENT")
    print("================================")

    # Step 1: Load dataset
    print("\n[1] Loading dataset...")

    df = load_source(config["source"])

    print("Dataset loaded:", len(df), "rows")

    # Step 2: Execute LangGraph agents
    print("\n[2] Running AI agents...")

    result = run_pipeline(df, config)

    cleaned_df = result["cleaned_df"]
    validation = result["validation"]
    anomalies = result.get("anomalies", {})

    # Step 3: Prepare output folder
    output_dir = Path(
        config.get("output_dir", "data/cleaned")
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    table_name = config.get(
        "table_name",
        "cleaned_data"
    )

    # Step 4: Preserve candidate dataset
    candidate_path = (
        output_dir / f"{table_name}_pending_review.csv"
    )

    cleaned_df.to_csv(
        candidate_path,
        index=False
    )

    # Step 5: Generate anomaly review queue
    review_records = []

    for anomaly in anomalies.get("anomalies", []):

        row_index = anomaly["row"]

        record = {
            "row_index": row_index,
            "column": anomaly["column"],
            "value": anomaly["value"],
            "reason": anomaly["reason"],
            "severity": anomaly["severity"]
        }

        if 0 <= row_index < len(cleaned_df):
            for column, value in cleaned_df.iloc[
                row_index
            ].items():
                record[f"data_{column}"] = value

        review_records.append(record)

    review_path = output_dir / f"{table_name}_review_queue.csv"

    pd.DataFrame(review_records).to_csv(
        review_path,
        index=False
    )

    # Step 6: Display validation results
    print("\n================================")
    print(" DATA QUALITY SUMMARY")
    print("================================")

    print("Original rows:", len(df))
    print("Cleaned rows:", len(cleaned_df))

    print(
        "Anomalies detected:",
        anomalies.get("total_anomalies", 0)
    )

    print("Validation passed:", validation["passed"])

    for warning in validation.get("warnings", []):
        print("WARNING:", warning)

    for issue in validation.get("errors", []):
        print("ERROR:", issue)

    # Step 7: Human approval
    print("\n================================")
    print(" HUMAN APPROVAL REQUIRED")
    print("================================")

    print("Candidate file:", candidate_path)
    print("Review queue:", review_path)

    approved = False

    if not validation["passed"]:

        print("\nPublication BLOCKED.")
        print("Resolve validation errors before publishing.")

    else:

        print("\nReview the suspicious transactions before proceeding.")

        while True:

            choice = input(
                "\nApprove publication? (yes/no): "
            ).strip().lower()

            if choice in ["yes", "y"]:
                approved = True
                break

            elif choice in ["no", "n"]:
                approved = False
                break

            else:
                print("Please enter yes or no.")

    # Step 8: Generate final report
    report = result.get("report", {})

    report["human_approval"] = {
        "approved": approved,
        "status": (
            "approved" if approved
            else "rejected_or_blocked"
        )
    }

    report["candidate_file"] = str(candidate_path)
    report["review_queue_file"] = str(review_path)

    # Step 9: Publish only when approved
    if approved:

        print("\nPublishing approved dataset...")

        outputs = save_outputs(
            cleaned_df,
            report,
            str(output_dir),
            table_name
        )

        print("\nSUCCESS! Dataset approved and published.")

        for name, path in outputs.items():
            print(f"{name}: {path}")

    else:

        report_path = (
            output_dir / f"{table_name}_report.json"
        )

        report_path.write_text(
            json.dumps(
                report,
                indent=2,
                default=str
            ),
            encoding="utf-8"
        )

        print("\nDataset NOT published.")
        print("Candidate and review queue have been preserved.")
        print("Report:", report_path)

    print("\n================================")
    print(" WORKFLOW COMPLETED")
    print("================================")


if __name__ == "__main__":
    main()
