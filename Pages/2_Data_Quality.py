import pandas as pd
import streamlit as st

from src.quality_metrics import missing_mask
from src.session import LONG, csv_bytes, require_result, short_table


DIMENSIONS = {
    "Completeness": ("completeness", "Share of cells holding a real value. Unknown does not count."),
    "Uniqueness": ("uniqueness", "Share of rows that are not repeats."),
    "Validity": ("validity", "Share of values that fit their column, such as real dates."),
    "Consistency": ("consistency", "Share of values using one agreed spelling."),
}

st.title("Data quality")
require_result()
before, after = st.session_state.before, st.session_state.after

change = after["quality_score"] - before["quality_score"]
st.metric("Overall score after cleaning", f"{after['quality_score']:.1f}%",
          f"{change:+.1f} points", width="content")

for column, (label, (key, explanation)) in zip(st.columns(4), DIMENSIONS.items()):
    old, new = before[key], after[key]
    column.metric(
        label, "Not checked" if new is None else f"{new:.1f}%",
        None if old is None or new is None else f"{new - old:+.1f} points",
        help=explanation, border=True, height="stretch",
    )

st.subheader("Columns with the most gaps")
raw_df, cleaned_df = st.session_state.raw_df, st.session_state.cleaned_df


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

report = pd.DataFrame({
    "Measure": ["Overall", *DIMENSIONS],
    "Before (%)": [before["quality_score"], *(before[k] for k, _ in DIMENSIONS.values())],
    "After (%)": [after["quality_score"], *(after[k] for k, _ in DIMENSIONS.values())],
})
st.download_button("Quality report", csv_bytes(report), "quality_report.csv", "text/csv",
                   icon=":material/download:", on_click="ignore")
