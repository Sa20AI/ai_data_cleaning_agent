import pandas as pd
import streamlit as st

from src.column_quality_agent import analyze_column_quality, get_columns_needing_attention
from src.quality_comparison import comparison_table
from src.quality_metrics import missing_mask
from src.session import LONG, csv_bytes, metric_row, require_result, short_table


DIMENSIONS = {
    "Completeness": ("completeness", "Share of cells holding a real value. Unknown does not count."),
    "Uniqueness": ("uniqueness", "Share of rows that are not repeats."),
    "Validity": ("validity", "Share of values that fit their column, such as real dates."),
    "Consistency": ("consistency", "Share of values that agree with the rest of the table: "
                                   "one spelling per category, and formulas that add up."),
}

st.title("Data quality")
result = require_result()
comparison = st.session_state.comparison
before, after = st.session_state.before, st.session_state.after

change = after["quality_score"] - before["quality_score"]
st.metric("Overall score after cleaning", f"{after['quality_score']:.1f}%",
          f"{change:+.1f} points", width="content")
for drop in comparison["regressions"]:
    st.warning(f"{drop['dimension'].title()} fell by {drop['decline']:.1f} points during cleaning.")
if comparison["introduced_missing_values"]:
    st.caption(f"{comparison['introduced_missing_values']:,} values were cleared because they were "
               "not valid. The list of changes shows each one.")

for column, (label, (key, explanation)) in zip(st.columns(4), DIMENSIONS.items()):
    old, new = before[key], after[key]
    column.metric(
        label, "Not checked" if new is None else f"{new:.1f}%",
        None if old is None or new is None else f"{new - old:+.1f} points",
        help=explanation, border=True, height="stretch",
    )

raw_df, cleaned_df = st.session_state.raw_df, st.session_state.cleaned_df


@st.cache_data(show_spinner=False, max_entries=3)
def column_health(digest, state, _cleaned, _rules):
    return analyze_column_quality(_cleaned, _rules)


st.subheader("Column health")
health, totals = column_health(
    st.session_state.source_hash, (len(cleaned_df), str(after)), cleaned_df, result["quality_rules"]
)
metric_row([
    ("Healthy", totals["healthy_columns"], "Scores 90% or more after cleaning."),
    ("Need attention", totals["attention_columns"], "Scores between 70% and 90%."),
    ("Critical", totals["critical_columns"], "Scores below 70%."),
])
weak = get_columns_needing_attention(health)
if not weak.empty:
    percent = st.column_config.NumberColumn(format="%.1f%%")
    short_table(
        weak.sort_values("column_quality_score")[
            ["column", "column_quality_score", "completeness", "validity", "consistency"]
        ].rename(columns={
            "column": "Column", "column_quality_score": "Score", "completeness": "Completeness",
            "validity": "Validity", "consistency": "Consistency",
        }),
        LONG, "Columns that still need attention, worst first", "columns",
        column_config={c: percent for c in ("Score", "Completeness", "Validity", "Consistency")},
    )

st.subheader("Columns with the most gaps")


@st.cache_data(show_spinner=False, max_entries=3)
def gaps_by_column(digest, rows, _raw, _cleaned) -> pd.DataFrame:
    from src.auto_clean import unique_names

    old = missing_mask(_raw)
    old.columns = unique_names(_raw.columns)
    table = pd.DataFrame({
        "Missing before (%)": old.mean() * 100,
        "Missing after (%)": missing_mask(_cleaned).mean() * 100,
    }).dropna()
    table = table[table.max(axis=1) > 0].round(1)
    return table.sort_values("Missing after (%)", ascending=False).rename_axis("Column").reset_index()


gaps = gaps_by_column(st.session_state.source_hash, (len(cleaned_df), str(after)), raw_df, cleaned_df)
if gaps.empty:
    st.caption("No column has missing values.")
else:
    st.caption("Categories labelled Unknown still count as missing here.")
    share = st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.1f%%")
    short_table(gaps, LONG, "Missing values per column before and after cleaning", "columns",
                column_config={"Missing before (%)": share, "Missing after (%)": share})

report = pd.concat([
    comparison_table(comparison),
    pd.DataFrame([{
        "Quality Dimension": "Overall", "Before Cleaning": before["quality_score"],
        "After Cleaning": after["quality_score"], "Change": comparison["overall_improvement"],
    }]),
], ignore_index=True)
st.download_button("Quality report", csv_bytes(report), "quality_report.csv", "text/csv",
                   icon=":material/download:", on_click="ignore")
