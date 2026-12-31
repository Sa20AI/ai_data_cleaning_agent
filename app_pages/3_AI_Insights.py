import pandas as pd
import streamlit as st

from src.drift_detection import create_baseline, load_baseline
from src.session import LONG, SHORT, csv_bytes, metric_row, require_result, short_table


KIND_NAMES = {
    "numeric": "Number", "date": "Date", "boolean": "Yes or no", "identifier": "Identifier",
    "person_name": "Person's name", "email": "Email", "phone": "Phone", "url": "Web address",
    "text": "Free text", "category": "Category", "gender": "Category",
    "country": "Country", "place": "Place",
}

st.title("Insights")
result = require_result()
audit = result["cleaning_audit"]
planner = result.get("planner", {})
kinds = audit.get("kinds", {})
relationships = audit.get("relationships", [])
by_design = audit.get("meaningful_blanks", {})
drift = result.get("drift_result", {})
has_baseline = drift.get("overall_status") not in {"Baseline Not Found", "Disabled", None}

metric_row([
    ("Columns understood", len(kinds)),
    ("Formulas found", len(relationships), "Arithmetic that links columns."),
    ("Columns blank for a reason", len(by_design)),
    ("Changes since baseline", drift.get("total_drift_issues", 0) if has_baseline else "No baseline"),
])

columns_tab, patterns_tab, drift_tab = st.tabs(["Columns", "Patterns", "Change over time"])

with columns_tab:
    advice = planner.get("columns", {})
    cleaned_df = st.session_state.cleaned_df
    table = pd.DataFrame([
        {
            "Column": column, "Holds": KIND_NAMES.get(kind, kind),
            "Meaning (AI)": advice.get(column, {}).get("meaning", ""),
            "Different values": int(cleaned_df[column].nunique()),
        }
        for column, kind in kinds.items()
    ])
    if not advice and not table.empty:
        table = table.drop(columns="Meaning (AI)")
    short_table(table, LONG, "What each column holds", "columns")
    for concern in planner.get("concerns", []):
        st.markdown(f":material/lightbulb: {concern}")

with patterns_tab:
    patterns = [
        f"`{r['result']} = {r['a']} {r['op']} {r['b']}` held in "
        f"{r['rows_matching'] / r['rows_checked']:.1%} of the rows checked."
        for r in relationships
    ] + [f"`{column}`: {why}" for column, why in by_design.items()]
    for pattern in patterns[:SHORT]:
        st.markdown(f"- {pattern}")
    if len(patterns) > SHORT:
        st.caption(f"And {len(patterns) - SHORT} more.")
    if not patterns:
        st.caption("No formulas or meaningful blanks were found in this file.")

with drift_tab:
    name = st.session_state.config["drift_detection"]["baseline_name"]
    if has_baseline:
        severity = drift.get("severity_counts", {})
        metric_row([
            ("High", int(severity.get("High", 0))),
            ("Medium", int(severity.get("Medium", 0))),
            ("Low", int(severity.get("Low", 0))),
            ("Columns added or removed",
             len(drift.get("added_columns", [])) + len(drift.get("removed_columns", []))),
        ])
        findings = pd.DataFrame(drift.get("drift_results", []))
        if findings.empty:
            st.caption("Nothing important has changed since the baseline.")
        else:
            order = findings["severity"].map({"High": 0, "Medium": 1, "Low": 2}).fillna(3)
            by_column = (
                findings.assign(_order=order).sort_values("_order", kind="stable")
                .groupby("column", sort=False)
                .agg(changes=("drift_type", "size"), severity=("severity", "first"),
                     kind=("drift_type", "first")).reset_index()
            )
            by_column.columns = ["Column", "Changes", "Highest severity", "Main change"]
            short_table(by_column, SHORT, "Columns that changed most since the baseline", "columns")
            st.download_button("All changes", csv_bytes(findings), f"{name}_drift.csv", "text/csv",
                               icon=":material/download:", on_click="ignore")
    else:
        st.write("Save this file as a baseline, and the next file like it will be compared "
                 "with it. Publishing with a recipe does this for you.")

    try:
        load_baseline(name)
        saved = True
    except FileNotFoundError:
        saved = False
    if st.button("Replace the baseline" if saved else "Save as baseline",
                 icon=":material/bookmark:"):
        try:
            create_baseline(st.session_state.cleaned_df, name)
            st.success("Baseline saved.")
        except Exception as error:
            st.error(str(error), title="The baseline could not be saved")
