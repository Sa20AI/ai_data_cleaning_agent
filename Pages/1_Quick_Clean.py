import hashlib
import io
import json
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from src.ai_provider import current_provider
from src.agent import run_pipeline
from src.approval import PENDING, apply_decisions, group_anomalies
from src.connectors import read_table, save_audit_record, save_outputs
from src.quality_metrics import calculate_quality_metrics
from src.session import (
    LONG, csv_bytes, metric_row, reset_state, safe_stem, short_table, summarise_steps,
)


ROOT = Path(__file__).resolve().parent.parent
SAMPLE = ROOT / "data" / "raw" / "dirty_cafe_sales.csv"
EXCEL_ROWS = 200_000

load_dotenv()


@st.cache_data(show_spinner="Reading the file", max_entries=3)
def load_file(data: bytes, name: str) -> pd.DataFrame:
    return read_table(data, name)


@st.cache_data(show_spinner=False, max_entries=3)
def first_look(digest: str, _df: pd.DataFrame) -> dict:
    return calculate_quality_metrics(_df)


def use_file(data: bytes, name: str):
    # The contents decide, so a changed file with the same name starts afresh.
    digest = hashlib.sha256(data).hexdigest()
    if digest != st.session_state.source_hash or name != st.session_state.source_name:
        raw = load_file(data, name)
        if raw.empty:
            raise ValueError("The file has headings but no rows.")
        reset_state(source_name=name, source_hash=digest, raw_df=raw)


def excel_bytes(data: pd.DataFrame) -> bytes:
    buffer = io.BytesIO()
    data.to_excel(buffer, index=False)
    return buffer.getvalue()


st.title("Clean data")

# =========================================================
# 1. CHOOSE A FILE
# =========================================================

uploaded = st.file_uploader("CSV or Excel file", type=["csv", "xlsx", "xls"])
sample = st.button("Try the sample file", icon=":material/table_view:")

try:
    if uploaded is not None:
        use_file(uploaded.getvalue(), uploaded.name)
    elif sample:
        use_file(SAMPLE.read_bytes(), SAMPLE.name)
except Exception as error:
    reset_state()
    st.error(str(error), title="This file could not be read")

raw_df = st.session_state.raw_df
if raw_df is None:
    st.stop()

st.subheader(st.session_state.source_name)
look = first_look(st.session_state.source_hash, raw_df)
metric_row([
    ("Rows", len(raw_df)),
    ("Columns", len(raw_df.columns)),
    ("Missing values", look["missing_cells"],
     "Includes text such as ERROR, UNKNOWN and N/A."),
    ("Duplicate rows", look["duplicate_rows"]),
])

# =========================================================
# 2. CLEAN
# =========================================================

with st.container(horizontal=True, vertical_alignment="bottom"):
    gaps = st.segmented_control(
        "Missing values", ["Recover and estimate", "Recover only"],
        default="Recover and estimate", required=True, key="gap_choice",
        help="Recover: fill a gap only when other columns prove the value. "
             "Estimate: also use a typical value, or the label Unknown.",
    )
    leftovers = st.segmented_control(
        "Rows that still have gaps", ["Keep", "Remove"],
        default="Keep", required=True, key="leftover_choice",
        help="Names, dates and contact details are never invented, so some gaps can remain.",
    )
    use_ai = st.toggle(
        "Use AI", value=True, key="use_ai",
        help=f"Sends column names, categories, number ranges and a few dates to {current_provider().name}. "
             "Names, contact details, IDs and free text are not sent.",
    )
    start = st.button("Clean data", type="primary", icon=":material/cleaning_services:")

if start:
    try:
        config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
        config["llm_enabled"] = use_ai
        config["source"] = {"type": "upload", "path": st.session_state.source_name}
        config["drift_detection"] = {
            "enabled": True, "baseline_name": safe_stem(st.session_state.source_name),
        }
        config.setdefault("cleaning", {}).update(
            gap_filling="smart" if gaps == "Recover and estimate" else "exact",
            leftover_rows="drop" if leftovers == "Remove" else "keep",
        )
        with st.spinner("Studying and cleaning the data"):
            result = run_pipeline(raw_df, config)
            rules = result["quality_rules"]
            filled = result["cleaning_audit"].get("filled_rows", ())
            reset_state(
                source_name=st.session_state.source_name,
                source_hash=st.session_state.source_hash,
                raw_df=raw_df, result=result, cleaned_df=result["cleaned_df"], config=config,
                before=calculate_quality_metrics(raw_df, rules),
                after=calculate_quality_metrics(result["cleaned_df"], rules, filled),
                groups=group_anomalies(result["anomalies"]),
            )
    except Exception as error:
        st.error(str(error), title="The data could not be cleaned")

result = st.session_state.result
if result is None:
    st.stop()

# =========================================================
# 3. RESULT
# =========================================================

cleaned_df = st.session_state.cleaned_df
before, after = st.session_state.before, st.session_state.after
audit = result["cleaning_audit"]
summary = audit["steps"][-1]
groups = st.session_state.groups
planner = result.get("planner", {})
by_design = audit.get("meaningful_blanks", {})
leftover = audit.get("leftovers", [])
unsolved = [item for item in leftover if item["column"] not in by_design]

st.subheader("Result")
if planner.get("used") == "ai":
    st.caption(f":material/smart_toy: Planned with AI ({planner.get('provider', '')}). {planner.get('summary', '')}")
elif st.session_state.config.get("llm_enabled"):
    st.warning(
        f"{planner.get('reason', '')} The built-in rules cleaned the file instead.",
        title="AI was not used",
    )

metric_row([
    ("Quality score", f"{after['quality_score']:.1f}%",
     f"It was {before['quality_score']:.1f}% before cleaning."),
    ("Rows kept", len(cleaned_df), f"{len(raw_df) - len(cleaned_df):,} rows were removed."),
    ("Values recovered", summary.get("recovered", 0),
     "Worked out from other columns in the same data."),
    ("Values estimated", summary.get("estimated", 0),
     "Filled with a typical value. These are not facts."),
])
metric_row([
    ("Labelled Unknown", summary.get("labelled", 0),
     "Categories nobody can determine from this file."),
    ("Still blank", sum(item["blank"] for item in unsolved),
     "Not invented, because a made-up value would mislead."),
    ("Blank for a reason", sum(i["blank"] for i in leftover if i["column"] in by_design),
     "The value does not apply to these rows."),
    ("Values to review", int(groups["count"].sum()),
     "Unusual values that a person should check."),
])

steps_tab, preview_tab, gaps_tab = st.tabs(["What was done", "Preview", "What is left"])
with steps_tab:
    steps = summarise_steps(audit["steps"])
    if steps.empty:
        st.caption("The file was already clean.")
    else:
        short_table(steps, LONG, "Cleaning actions with how many values each one changed", "actions")
with preview_tab:
    st.dataframe(cleaned_df.head(LONG), hide_index=True, alt="First rows of the cleaned data")
with gaps_tab:
    for note in audit.get("notes", [])[:3]:
        st.caption(note)
    if leftover:
        short_table(
            pd.DataFrame(leftover).rename(
                columns={"column": "Column", "blank": "Blank", "why": "Why"}
            ).sort_values("Blank", ascending=False),
            LONG, "Columns that still have blanks, and why", "columns",
        )
    else:
        st.caption("Every cell has a value.")

# =========================================================
# 4. PUBLISH AND DOWNLOAD
# =========================================================

st.subheader("Publish")
pending = int((groups["decision"] == PENDING).sum())

if not result["validation"]["passed"]:
    st.error(" ".join(result["validation"]["errors"]), title="Checks failed")
elif pending:
    st.write(f"**{pending}** kinds of unusual value need a decision before you can publish.")
    st.page_link("Pages/4_Review_Approval.py", label="Review them", icon=":material/rule:")
elif not st.session_state.published:
    if st.button("Approve and publish", type="primary", icon=":material/check:"):
        try:
            final, effect = apply_decisions(cleaned_df, result["anomalies"], groups)
            if final.empty:
                raise ValueError("Your review decisions would remove every row.")
            intact = not effect["rows_removed"]
            score = calculate_quality_metrics(
                final, result["quality_rules"], audit.get("filled_rows", ()) if intact else ()
            )["quality_score"]
            report = {
                **result["report"],
                "human_approval": {
                    "approved": True, **effect,
                    "decisions": groups.to_dict(orient="records"),
                },
            }
            outputs = save_outputs(
                final, report,
                str(ROOT / st.session_state.config.get("output_dir", "data/cleaned")),
                safe_stem(st.session_state.source_name), result.get("changes"),
            )
            save_audit_record({
                "dataset_name": st.session_state.source_name,
                "original_rows": len(raw_df), "cleaned_rows": len(final),
                "original_columns": len(raw_df.columns), "cleaned_columns": len(final.columns),
                "quality_score_before": before["quality_score"],
                "quality_score_after": score,
                "values_recovered": summary.get("recovered", 0),
                "values_estimated": summary.get("estimated", 0),
                "planned_by": planner.get("used", "rules"),
                "anomalies_detected": int(groups["count"].sum()),
                "validation_status": "Passed", "human_approval_status": "Approved",
                "reviewed_records": int(groups["count"].sum()),
                "output_files": outputs, "publication_status": "Published",
            })
            st.session_state.update(final_df=final, outputs=outputs, published=True)
            st.rerun()
        except Exception as error:
            st.error(str(error), title="The dataset could not be published")

if st.session_state.published:
    final = st.session_state.final_df
    stem = safe_stem(st.session_state.source_name)
    st.success(f"{len(final):,} rows are ready to download.", title="Published")
    with st.container(horizontal=True):
        st.download_button(
            "Cleaned CSV", lambda: csv_bytes(final), f"{stem}_cleaned.csv", "text/csv",
            icon=":material/download:", type="primary", on_click="ignore",
        )
        if len(final) <= EXCEL_ROWS:
            st.download_button(
                "Cleaned Excel", lambda: excel_bytes(final), f"{stem}_cleaned.xlsx",
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                icon=":material/download:", on_click="ignore",
            )
        changes = result.get("changes")
        if changes is not None and not changes.empty:
            st.download_button(
                "List of changes", lambda: csv_bytes(changes), f"{stem}_changes.csv", "text/csv",
                icon=":material/download:", on_click="ignore",
                help="Every value that was changed, with before, after and the reason.",
            )
