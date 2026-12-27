
import pandas as pd
import streamlit as st

from src.connectors import load_audit_history


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Audit History | AI Data Cleaning Agent",
    page_icon="📚",
    layout="wide",
)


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
    st.page_link("pages/6_Audit_History.py", label="Audit History", icon="📚")


# =========================================================
# PAGE HEADER
# =========================================================

st.title("📚 Audit History")

st.caption(
    "Review historical dataset cleaning runs, "
    "quality improvements, approvals and publications."
)

st.divider()


# =========================================================
# LOAD AUDIT HISTORY
# =========================================================

try:
    audit_df = load_audit_history()

except Exception as error:
    audit_df = pd.DataFrame()
    st.error(f"Unable to load audit history: {error}")


if audit_df is None or audit_df.empty:

    st.info(
        "No audit history records are available yet. "
        "Publish a cleaned dataset to create your first record."
    )

    if st.button("🔄 Refresh Audit History"):
        st.rerun()

else:

    # =====================================================
    # PREPARE AUDIT DATA
    # =====================================================

    audit_df = audit_df.copy()

    if "audit_timestamp" in audit_df.columns:

        audit_df["audit_timestamp"] = pd.to_datetime(
            audit_df["audit_timestamp"],
            errors="coerce",
            utc=True,
        )

        audit_df = audit_df.sort_values(
            "audit_timestamp",
            ascending=False,
            na_position="last",
        )

    # =====================================================
    # AUDIT OVERVIEW
    # =====================================================

    st.subheader("Audit Overview")

    total_runs = len(audit_df)

    published_runs = (
        audit_df["publication_status"]
        .astype(str)
        .str.lower()
        .eq("published")
        .sum()
        if "publication_status" in audit_df.columns
        else 0
    )

    failed_validations = (
        audit_df["validation_status"]
        .astype(str)
        .str.lower()
        .eq("failed")
        .sum()
        if "validation_status" in audit_df.columns
        else 0
    )

    unique_datasets = (
        audit_df["dataset_name"].nunique()
        if "dataset_name" in audit_df.columns
        else 0
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Audit Records", total_runs)
    col2.metric("Published Runs", int(published_runs))
    col3.metric("Failed Validations", int(failed_validations))
    col4.metric("Unique Datasets", unique_datasets)

    st.divider()

    # =====================================================
    # FILTER AUDIT HISTORY
    # =====================================================

    st.subheader("Filter Audit Records")

    filter_col1, filter_col2 = st.columns(2)

    if "dataset_name" in audit_df.columns:

        dataset_options = ["All"] + sorted(
            audit_df["dataset_name"]
            .dropna()
            .astype(str)
            .unique()
            .tolist()
        )

    else:
        dataset_options = ["All"]

    selected_dataset = filter_col1.selectbox(
        "Filter by dataset",
        dataset_options,
        key="audit_dataset_filter",
    )

    if "publication_status" in audit_df.columns:

        status_options = ["All"] + sorted(
            audit_df["publication_status"]
            .dropna()
            .astype(str)
            .unique()
            .tolist()
        )

    else:
        status_options = ["All"]

    selected_status = filter_col2.selectbox(
        "Filter by publication status",
        status_options,
        key="audit_status_filter",
    )

    filtered_audit = audit_df.copy()

    if (
        selected_dataset != "All"
        and "dataset_name" in filtered_audit.columns
    ):
        filtered_audit = filtered_audit[
            filtered_audit["dataset_name"].astype(str)
            == selected_dataset
        ]

    if (
        selected_status != "All"
        and "publication_status" in filtered_audit.columns
    ):
        filtered_audit = filtered_audit[
            filtered_audit["publication_status"].astype(str)
            == selected_status
        ]

    st.caption(
        f"Showing {len(filtered_audit)} of "
        f"{len(audit_df)} audit records."
    )

    st.divider()

    # =====================================================
    # HISTORICAL CLEANING RUNS
    # =====================================================

    st.subheader("Historical Cleaning Runs")

    display_df = filtered_audit.copy()

    if "audit_timestamp" in display_df.columns:

        display_df["audit_timestamp"] = (
            display_df["audit_timestamp"]
            .dt.strftime("%Y-%m-%d %H:%M:%S UTC")
        )

    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True,
    )

    st.divider()

    # =====================================================
    # QUALITY IMPROVEMENT HISTORY
    # =====================================================

    st.subheader("Data Quality Improvement History")

    required_columns = [
        "dataset_name",
        "quality_score_before",
        "quality_score_after",
    ]

    if all(
        column in filtered_audit.columns
        for column in required_columns
    ):

        quality_df = filtered_audit[
            required_columns
        ].copy()

        quality_df["quality_score_before"] = pd.to_numeric(
            quality_df["quality_score_before"],
            errors="coerce",
        )

        quality_df["quality_score_after"] = pd.to_numeric(
            quality_df["quality_score_after"],
            errors="coerce",
        )

        quality_df["Quality Improvement"] = (
            quality_df["quality_score_after"]
            - quality_df["quality_score_before"]
        )

        quality_df = quality_df.dropna(
            subset=[
                "quality_score_before",
                "quality_score_after",
            ]
        )

        if not quality_df.empty:

            st.dataframe(
                quality_df,
                use_container_width=True,
                hide_index=True,
            )

            chart_df = quality_df[
                [
                    "quality_score_before",
                    "quality_score_after",
                ]
            ].reset_index(drop=True)

            chart_df.index = [
                f"Run {i + 1}"
                for i in range(len(chart_df))
            ]

            st.line_chart(chart_df)

        else:
            st.info(
                "No valid quality score comparisons are available."
            )

    else:
        st.info(
            "Quality score comparison data is not available "
            "in the audit records."
        )

    st.divider()

    # =====================================================
    # SELECTED AUDIT RECORD DETAILS
    # =====================================================

    st.subheader("Audit Record Details")

    if not filtered_audit.empty:

        record_options = list(range(len(filtered_audit)))

        selected_record_index = st.selectbox(
            "Select an audit record",
            record_options,
            format_func=lambda index: (
                f"{filtered_audit.iloc[index].get('dataset_name', 'Unknown dataset')} "
                f"| {filtered_audit.iloc[index].get('audit_timestamp', 'Unknown date')}"
            ),
            key="audit_record_selector",
        )

        selected_record = filtered_audit.iloc[
            selected_record_index
        ]

        st.json(selected_record.to_dict())

    else:
        st.info("No records match the selected filters.")

    st.divider()

    # =====================================================
    # EXPORT AUDIT HISTORY
    # =====================================================

    st.subheader("Export Audit History")

    download_col1, download_col2 = st.columns(2)

    with download_col1:
        st.download_button(
            label="⬇️ Download Filtered Audit History",
            data=filtered_audit.to_csv(
                index=False
            ).encode("utf-8"),
            file_name="audit_history.csv",
            mime="text/csv",
            key="download_audit_history",
            use_container_width=True,
        )

    with download_col2:
        st.download_button(
            label="⬇️ Download Complete Audit History",
            data=audit_df.to_csv(
                index=False
            ).encode("utf-8"),
            file_name="complete_audit_history.csv",
            mime="text/csv",
            key="download_complete_audit_history",
            use_container_width=True,
        )

    st.divider()

    if st.button(
        "🔄 Refresh Audit History",
        key="refresh_audit_history",
    ):
        st.rerun()
