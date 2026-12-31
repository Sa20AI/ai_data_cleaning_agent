"""Clean a dataset from the command line.

    python run.py --config config.json                  asks before publishing
    python run.py --config config.json --approve auto   for scheduled runs

Exit codes: 0 published, 1 failed, 2 wrong arguments, 3 held for review.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from src.agent import run_pipeline
from src.approval import KEEP, group_anomalies
from src.connectors import load_source
from src.issue_prioritization import issue_summary, prioritize_issues
from src.publishing import publish
from src.quality_comparison import compare_quality


PUBLISHED, FAILED, HELD = 0, 1, 3
FILE_SOURCES = {"csv", "excel", "xlsx", "xls"}


def parse_arguments(argv=None):
    parser = argparse.ArgumentParser(description="Clean a dataset and publish the result.")
    parser.add_argument("--config", default="config.json", type=Path,
                        help="settings file (default: config.json)")
    parser.add_argument(
        "--approve", choices=["ask", "auto", "always", "never"], default="ask",
        help="ask: a person decides (default). auto: publish only if nothing was flagged. "
             "always: publish even if values were flagged. never: only prepare the files.",
    )
    parser.add_argument("--no-ai", action="store_true", help="use the built-in rules only")
    return parser.parse_args(argv)


def load_config(path: Path) -> dict:
    """Read the settings. Relative paths in them start from the settings file."""
    if not path.is_file():
        raise FileNotFoundError(f"Settings file not found: {path}")
    try:
        config = json.loads(path.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as error:
        raise ValueError(f"{path} is not valid JSON: {error}") from error
    if not isinstance(config, dict) or not isinstance(config.get("source"), dict) \
            or "type" not in config["source"]:
        raise ValueError(f"{path} needs a \"source\" section with a \"type\".")

    folder = path.resolve().parent
    if config["source"]["type"].lower() in FILE_SOURCES:
        if "path" not in config["source"]:
            raise ValueError(f"{path} needs a \"path\" in its \"source\" section.")
        config["source"]["path"] = str(folder / config["source"]["path"])
    config["output_dir"] = str(folder / config.get("output_dir", "data/cleaned"))
    config.setdefault("table_name", "cleaned_data")
    return config


def save_for_review(result, output_dir: Path, table_name: str) -> tuple[Path, Path]:
    """Save the cleaned rows and the flagged values without publishing them."""
    output_dir.mkdir(parents=True, exist_ok=True)
    cleaned = result["cleaned_df"]
    candidate = output_dir / f"{table_name}_pending_review.csv"
    queue = output_dir / f"{table_name}_review_queue.csv"
    cleaned.to_csv(candidate, index=False)

    flagged = pd.DataFrame(
        result["anomalies"]["anomalies"], columns=["row", "column", "value", "reason", "severity"]
    )
    rows = cleaned.iloc[flagged["row"].astype(int)].add_prefix("data_").reset_index(drop=True)
    flagged = flagged.rename(columns={"row": "row_index"})
    pd.concat([flagged, rows], axis=1).to_csv(queue, index=False)
    return candidate, queue


def show_summary(raw_df, result, groups, comparison):
    before, after = comparison["before"]["quality_score"], comparison["after"]["quality_score"]
    validation = result["validation"]
    planner = result.get("planner", {})
    print(f"Rows:           {len(raw_df):,} in, {len(result['cleaned_df']):,} out")
    print(f"Quality score:  {before:.1f}% before, {after:.1f}% after")
    print(f"Planned by:     {'AI' if planner.get('used') == 'ai' else 'built-in rules'}")
    if planner.get("used") != "ai" and planner.get("reason"):
        print(f"                {planner['reason']}")
    print(f"Flagged values: {int(groups['count'].sum()):,}")

    issues = prioritize_issues({"anomalies": groups.to_dict("records")}, validation)
    if not issues.empty:
        counts = issue_summary(issues)
        print("\nProblems by severity: " + ", ".join(
            f"{counts[level]} {level}" for level in ("critical", "high", "medium", "low")
        ))
        for _, issue in issues.head(10).iterrows():
            print(f"  [{issue['Severity']}] {issue['Column']}: {issue['Issue']} ({issue['Frequency']:,}x)")
        if len(issues) > 10:
            print(f"  ... and {len(issues) - 10} more")


def person_agrees() -> bool:
    nobody = "\nNobody is here to approve this. Use --approve auto for scheduled runs."
    if not sys.stdin or not sys.stdin.isatty():
        print(nobody)
        return False
    while True:
        try:
            answer = input("\nPublish this dataset? (yes/no): ").strip().lower()
        except EOFError:
            # Windows can report a keyboard when there is none.
            print(nobody)
            return False
        if answer in {"yes", "y"}:
            return True
        if answer in {"no", "n"}:
            return False
        print("Please enter yes or no.")


def run(arguments) -> int:
    config = load_config(arguments.config)
    if arguments.no_ai:
        config["llm_enabled"] = False
    output_dir, table_name = Path(config["output_dir"]), config["table_name"]

    print("Loading the data...")
    raw_df = load_source(config["source"])
    print(f"Cleaning {len(raw_df):,} rows...\n")
    result = run_pipeline(raw_df, config)

    groups = group_anomalies(result["anomalies"])
    comparison = compare_quality(
        raw_df, result["cleaned_df"], result["quality_rules"],
        result["cleaning_audit"].get("filled_rows", ()),
    )
    show_summary(raw_df, result, groups, comparison)

    passed = result["validation"]["passed"]
    if passed and (arguments.approve == "always" or (arguments.approve == "auto" and groups.empty)):
        approved_by = f"--approve {arguments.approve}"
    else:
        candidate, queue = save_for_review(result, output_dir, table_name)
        print(f"\nCleaned rows to check: {candidate}")
        print(f"Flagged values:        {queue}")
        if not passed:
            print("\nNot published: the data failed its checks.")
            return FAILED
        if arguments.approve != "ask" or not person_agrees():
            print("\nNot published: held for review.")
            return HELD
        approved_by = "reviewer"

    groups["decision"] = KEEP
    source_name = Path(config["source"].get("path") or table_name).name
    _, outputs = publish(
        raw_df, result, groups, comparison, source_name, output_dir, table_name, approved_by
    )
    print("\nPublished:")
    for name, path in outputs.items():
        print(f"  {name}: {path}")
    return PUBLISHED


def main(argv=None) -> int:
    # A scheduled run may write to a log that cannot hold every character.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    arguments = parse_arguments(argv)
    load_dotenv()
    try:
        return run(arguments)
    except Exception as error:
        print(f"\nFAILED: {error}", file=sys.stderr)
        return FAILED


if __name__ == "__main__":
    sys.exit(main())
