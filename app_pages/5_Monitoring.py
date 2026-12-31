import streamlit as st

from src.monitoring import LOG_FILE
from src.session import SHORT, load_log, metric_row, pipeline_runs


st.title("Monitoring")
log = load_log()
runs = pipeline_runs(log)
if runs.empty:
    st.info("Numbers will appear here after the first cleaning run.")
    st.stop()

completed = runs["Outcome"].eq("Completed")
typical = runs.loc[completed, "Seconds"].median()
metric_row([
    ("Runs", len(runs)),
    ("Success rate", f"{completed.mean():.0%}"),
    ("Failed runs", int((~completed).sum())),
    ("Typical time", "–" if typical != typical else f"{typical:.1f} s"),
])
metric_row([
    ("Rows processed", int(runs["Rows"].sum())),
    ("Agent steps completed", int(log["Message"].str.startswith("AGENT COMPLETED").sum())),
    ("Warnings", int(log["Level"].eq("WARNING").sum())),
    ("Errors", int(log["Level"].isin(["ERROR", "CRITICAL"]).sum())),
])

st.subheader(f"Last {min(SHORT, len(runs))} runs")
st.dataframe(runs.head(SHORT), hide_index=True, alt="The most recent cleaning runs")
st.download_button("Full log", LOG_FILE.read_bytes, "agent.log", "text/plain",
                   icon=":material/download:", on_click="ignore")
