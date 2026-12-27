
import pandas as pd
import streamlit as st

from src.monitoring import LOG_FILE


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Monitoring | AI Data Cleaning Agent",
    page_icon="📡",
    layout="wide",
)


# =========================================================
# HELPER FUNCTIONS
# =========================================================

def load_monitoring_logs():
    columns = [
        "Timestamp",
        "Level",
        "Logger",
        "Message",
    ]

    if not LOG_FILE.exists():
        return pd.DataFrame(columns=columns)

    records = []

    try:
        with LOG_FILE.open("r", encoding="utf-8") as file:
            for line in file:
                parts = line.strip().split(" | ", 3)

                if len(parts) == 4:
                    records.append({
                        "Timestamp": parts[0],
                        "Level": parts[1],
                        "Logger": parts[2],
                        "Message": parts[3],
                    })

    except Exception as error:
        st.error(f"Unable to read monitoring log: {error}")
        return pd.DataFrame(columns=columns)

    return pd.DataFrame(records, columns=columns)


def classify_log(message):
    message = str(message).upper()

    if "PIPELINE STARTED" in message:
        return "Pipeline Started"

    if "PIPELINE COMPLETED" in message:
        return "Pipeline Completed"

    if "PIPELINE FAILED" in message:
        return "Pipeline Failed"

    if "AGENT STARTED" in message:
        return "Agent Started"

    if "AGENT COMPLETED" in message:
        return "Agent Completed"

    if "AGENT FAILED" in message:
        return "Agent Failed"

    if "DATASET AUDIT" in message:
        return "Dataset Audit"

    return "Other"


# =========================================================
# SIDEBAR NAVIGATION
# =========================================================

with st.sidebar:
    st.title("🤖 AI Data Cleaning")
    st.caption("Navigation")

    st.page_link("app.py", label="Overview", icon="🏠")
    st.page_link("pages/1_Quick_Clean.py", label="Quick Clean", icon="🧹")
    st.page_link("pages/2_Data_Quality.py", label="Data Quality", icon="📊")
    st.page_link("pages/3_AI_Insights.py", label="AI Insights", icon="🧠")
    st.page_link("pages/4_Review_Approval.py", label="Review & Approval", icon="✅")
    st.page_link("pages/5_Monitoring.py", label="Monitoring", icon="📡")


# =========================================================
# PAGE HEADER
# =========================================================

st.title("📡 Monitoring Center")

st.caption(
    "Monitor pipeline execution, agent activity, "
    "warnings, failures and dataset audit events."
)

st.divider()


# =========================================================
# LOAD MONITORING DATA
# =========================================================

log_df = load_monitoring_logs()

if not log_df.empty:
    log_df["Event"] = log_df["Message"].apply(classify_log)


if log_df.empty:

    st.info(
        "No monitoring logs are available yet. "
        "Run the AI cleaning pipeline to generate monitoring events."
    )

    if st.button("🔄 Refresh Monitoring"):
        st.rerun()

else:

    # =====================================================
    # MONITORING OVERVIEW
    # =====================================================

    total_logs = len(log_df)

    successful_agents = int(
        log_df["Event"].eq("Agent Completed").sum()
    )

    failed_agents = int(
        log_df["Event"].eq("Agent Failed").sum()
    )

    pipeline_runs = int(
        log_df["Event"].isin([
            "Pipeline Completed",
            "Pipeline Failed",
        ]).sum()
    )

    warning_count = int(
        log_df["Level"].eq("WARNING").sum()
    )

    error_count = int(
        log_df["Level"].isin(["ERROR", "CRITICAL"]).sum()
    )

    st.subheader("Monitoring Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Log Events", total_logs)
    col2.metric("Completed Agents", successful_agents)
    col3.metric("Failed Agents", failed_agents)
    col4.metric("Pipeline Runs", pipeline_runs)

    col5, col6 = st.columns(2)

    col5.metric("Warnings", warning_count)
    col6.metric("Errors / Critical", error_count)

    st.divider()

    # =====================================================
    # AGENT EXECUTION ACTIVITY
    # =====================================================

    st.subheader("Agent Execution Activity")

    agent_logs = log_df[
        log_df["Event"].isin([
            "Agent Started",
            "Agent Completed",
            "Agent Failed",
        ])
    ].copy()

    if agent_logs.empty:
        st.info("No agent execution events found.")

    else:
        st.dataframe(
            agent_logs[
                ["Timestamp", "Event", "Message"]
            ].iloc[::-1],
            use_container_width=True,
            hide_index=True,
        )

    st.divider()

    # =====================================================
    # PIPELINE EXECUTION HISTORY
    # =====================================================

    st.subheader("Pipeline Execution History")

    pipeline_logs = log_df[
        log_df["Event"].isin([
            "Pipeline Started",
            "Pipeline Completed",
            "Pipeline Failed",
        ])
    ].copy()

    if pipeline_logs.empty:
        st.info("No pipeline execution history found.")

    else:
        st.dataframe(
            pipeline_logs[
                ["Timestamp", "Level", "Event", "Message"]
            ].iloc[::-1],
            use_container_width=True,
            hide_index=True,
        )

    st.divider()

    # =====================================================
    # WARNINGS AND ERRORS
    # =====================================================

    st.subheader("Warnings and Errors")

    problem_logs = log_df[
        log_df["Level"].isin([
            "WARNING",
            "ERROR",
            "CRITICAL",
        ])
    ].copy()

    if problem_logs.empty:
        st.success("No warnings or errors were recorded.")

    else:
        st.dataframe(
            problem_logs.iloc[::-1],
            use_container_width=True,
            hide_index=True,
        )

    st.divider()

    # =====================================================
    # DATASET AUDIT EVENTS
    # =====================================================

    st.subheader("Dataset Audit Events")

    audit_logs = log_df[
        log_df["Event"].eq("Dataset Audit")
    ].copy()

    if audit_logs.empty:
        st.info("No dataset audit events found.")

    else:
        st.dataframe(
            audit_logs[
                ["Timestamp", "Message"]
            ].iloc[::-1],
            use_container_width=True,
            hide_index=True,
        )

    st.divider()

    # =====================================================
    # RECENT MONITORING LOG
    # =====================================================

    st.subheader("Recent Monitoring Logs")

    with st.expander("Filter and inspect monitoring logs", expanded=True):

        filter_col, limit_col = st.columns(2)

        with filter_col:
            selected_level = st.selectbox(
                "Filter by log level",
                [
                    "All",
                    "INFO",
                    "WARNING",
                    "ERROR",
                    "CRITICAL",
                ],
                key="monitoring_log_level",
            )

        with limit_col:
            log_limit = st.selectbox(
                "Number of recent entries",
                [10, 20, 50, 100, "All"],
                index=1,
                key="monitoring_log_limit",
            )

        if selected_level != "All":
            filtered_logs = log_df[
                log_df["Level"] == selected_level
            ].copy()
        else:
            filtered_logs = log_df.copy()

        if log_limit != "All":
            display_logs = filtered_logs.tail(log_limit)
        else:
            display_logs = filtered_logs

        st.dataframe(
            display_logs.iloc[::-1],
            use_container_width=True,
            hide_index=True,
        )

        st.caption(
            f"Showing {len(display_logs)} of "
            f"{len(filtered_logs)} matching log entries."
        )

    # =====================================================
    # DOWNLOAD MONITORING LOGS
    # =====================================================

    st.download_button(
        "⬇️ Download Monitoring Logs",
        data=log_df.to_csv(index=False).encode("utf-8"),
        file_name="monitoring_logs.csv",
        mime="text/csv",
        use_container_width=True,
    )

    st.divider()

    # =====================================================
    # REFRESH
    # =====================================================

    if st.button("🔄 Refresh Monitoring Dashboard"):
        st.rerun()
