import pandas as pd
import streamlit as st

from src.connectors import load_audit_history
from src.session import SHORT, csv_bytes, metric_row


st.title("Audit history")
try:
    history = load_audit_history()
except ValueError as error:
    st.error(str(error), title="The audit history could not be read")
    st.stop()
if history.empty:
    st.info("Datasets you publish are recorded here.")
    st.stop()

history = history.iloc[::-1].reset_index(drop=True)
files = sorted(history["dataset_name"].dropna().astype(str).unique())
chosen = st.selectbox("File", ["All files", *files], key="audit_file")
if chosen != "All files":
    history = history[history["dataset_name"] == chosen].reset_index(drop=True)


def total(name):
    return int(pd.to_numeric(history.get(name, pd.Series(dtype=float)), errors="coerce").sum())


scores = history.reindex(columns=["quality_score_before", "quality_score_after"]).apply(
    pd.to_numeric, errors="coerce"
)
gain = (scores["quality_score_after"] - scores["quality_score_before"]).mean()
metric_row([
    ("Published", len(history)),
    ("Rows delivered", total("cleaned_rows")),
    ("Rows removed", max(0, total("original_rows") - total("cleaned_rows"))),
    ("Average quality change", "–" if pd.isna(gain) else f"{gain:+.2f} points"),
])

latest = history.head(SHORT)
st.subheader(f"Last {len(latest)} published")
st.dataframe(
    pd.DataFrame({
        "Published": pd.to_datetime(latest["audit_timestamp"], errors="coerce", utc=True),
        "File": latest["dataset_name"],
        "Rows in": latest["original_rows"], "Rows out": latest["cleaned_rows"],
        "Quality before": latest["quality_score_before"],
        "Quality after": latest["quality_score_after"],
    }),
    hide_index=True, alt="The most recently published datasets",
    column_config={
        "Published": st.column_config.DatetimeColumn(format="D MMM YYYY, HH:mm"),
        "Quality before": st.column_config.NumberColumn(format="%.1f%%"),
        "Quality after": st.column_config.NumberColumn(format="%.1f%%"),
    },
)
st.download_button("Full history", csv_bytes(history), "audit_history.csv", "text/csv",
                   icon=":material/download:", on_click="ignore")
