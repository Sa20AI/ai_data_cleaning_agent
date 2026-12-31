import pandas as pd
import streamlit as st

from src.connectors import load_audit_history
from src.session import SHORT, metric_row


st.title("AI data cleaning")
st.write(
    "Upload a messy file. The agent studies each column, repairs what it can prove, "
    "estimates what it reasonably can, and tells you what it could not fix."
)
if st.button("Clean a file", type="primary", icon=":material/arrow_forward:"):
    st.switch_page("app_pages/1_Quick_Clean.py")

try:
    history = load_audit_history()
except ValueError as error:
    st.error(f"The audit history could not be read: {error}")
    history = pd.DataFrame()

st.subheader("So far")
if history.empty:
    st.caption("Totals will appear here after you publish your first dataset.")
    st.stop()

scores = history.reindex(columns=["quality_score_before", "quality_score_after"]).apply(
    pd.to_numeric, errors="coerce"
)
gain = (scores["quality_score_after"] - scores["quality_score_before"]).mean()
rows = pd.to_numeric(history.get("cleaned_rows"), errors="coerce").sum()
metric_row([
    ("Datasets published", len(history)),
    ("Different files", int(history["dataset_name"].nunique())),
    ("Rows delivered", int(rows)),
    ("Average quality change", "–" if pd.isna(gain) else f"{gain:+.2f} points"),
])

st.subheader("Latest")
latest = history.iloc[::-1].head(SHORT)
st.dataframe(
    pd.DataFrame({
        "Published": pd.to_datetime(latest["audit_timestamp"], errors="coerce", utc=True),
        "File": latest["dataset_name"],
        "Rows": latest["cleaned_rows"],
        "Quality": latest["quality_score_after"],
    }),
    hide_index=True,
    alt="The most recently published datasets",
    column_config={
        "Published": st.column_config.DatetimeColumn(format="D MMM YYYY, HH:mm"),
        "Quality": st.column_config.NumberColumn(format="%.1f%%"),
    },
)
