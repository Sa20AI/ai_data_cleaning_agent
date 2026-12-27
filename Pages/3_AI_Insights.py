
import pandas as pd
import streamlit as st
from pathlib import Path

from src.root_cause_agent import root_cause_report

from src.drift_detection import (
    create_baseline,
    load_baseline,
)


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="AI Insights | AI Data Cleaning",
    page_icon="🧠",
    layout="wide",
)


# =========================================================
# HELPER FUNCTIONS
# =========================================================

def safe_number(value, default=0):
    """Convert values to numbers safely."""

    if value is None:
        return default

    try:
        number = pd.to_numeric(value, errors="coerce")

        if pd.isna(number):
            return default

        return float(number)

    except (TypeError, ValueError):
        return default


def show_download_button(dataframe, label, filename, key):
    """Display a CSV download button when data is available."""

    if dataframe is not None and not dataframe.empty:

        st.download_button(
            label=label,
            data=dataframe.to_csv(index=False).encode("utf-8"),
            file_name=filename,
            mime="text/csv",
            key=key,
        )


# =========================================================
# SIDEBAR NAVIGATION
# =========================================================

with st.sidebar:

    st.title("🤖 AI Data Cleaning")
    st.caption("Multi-Agent Data Quality Platform")

    st.divider()

    st.markdown("### Navigation")

    st.page_link(
        "app.py",
        label="Overview",
        icon="🏠",
    )

    st.page_link(
        "pages/1_Quick_Clean.py",
        label="Quick Clean",
        icon="🧹",
    )

    st.page_link(
        "pages/2_Data_Quality.py",
        label="Data Quality",
        icon="📊",
    )

    st.page_link(
        "pages/3_AI_Insights.py",
        label="AI Insights",
        icon="🧠",
    )

    st.divider()

    st.markdown("### AI Capabilities")

    st.markdown(
        """
        - Anomaly Detection
        - Data Drift Detection
        - Drift Recommendations
        - Baseline Management
        - Root Cause Analysis
        """
    )


# =========================================================
# PAGE HEADER
# =========================================================

st.title("🧠 AI Insights")

st.caption(
    "Understand unusual data patterns, detect dataset drift, "
    "and discover the possible causes of data quality issues."
)

st.divider()


# =========================================================
# LOAD PIPELINE RESULTS
# =========================================================

result = st.session_state.get("result")

cleaned_df = st.session_state.get("cleaned_df")

source_name = st.session_state.get("source_name")


# =========================================================
# CHECK RESULT AVAILABILITY
# =========================================================

if not result:

    st.warning(
        "No AI analysis results are available yet."
    )

    st.info(
        "Open Quick Clean, upload your dataset, "
        "and run the AI Cleaning Agents first."
    )

    st.page_link(
        "pages/1_Quick_Clean.py",
        label="Go to Quick Clean →",
        icon="🧹",
    )

    st.stop()


# Use the cleaned dataset stored in the pipeline result
# as a fallback if session state does not contain it.

if cleaned_df is None:

    cleaned_df = result.get("cleaned_df")


if cleaned_df is None:

    st.error(
        "The cleaned dataset is missing from the pipeline results. "
        "Please run the cleaning workflow again."
    )

    st.stop()


# =========================================================
# AI INSIGHTS OVERVIEW
# =========================================================

st.subheader("AI Analysis Overview")

anomalies = result.get("anomalies", {}) or {}

anomaly_list = anomalies.get("anomalies", []) or []

drift_result = result.get("drift_result", {}) or {}

drift_recommendations = result.get(
    "drift_recommendations",
    {},
) or {}

root_cause_result = result.get(
    "root_cause_result",
    {},
) or {}

root_summary = root_cause_result.get(
    "summary",
    {},
) or {}

root_findings = root_cause_result.get(
    "findings",
    [],
) or []

drift_status = drift_result.get(
    "overall_status",
    "Not Available",
)

total_drift_issues = safe_number(
    drift_result.get("total_drift_issues", 0)
)

total_root_findings = safe_number(
    root_summary.get("total_findings", len(root_findings))
)

overview1, overview2, overview3, overview4 = st.columns(4)

overview1.metric(
    "Anomaly Findings",
    len(anomaly_list),
)

overview2.metric(
    "Drift Issues",
    int(total_drift_issues),
)

overview3.metric(
    "Drift Status",
    drift_status,
)

overview4.metric(
    "Root Cause Findings",
    int(total_root_findings),
)

st.divider()


# =========================================================
# 1. ANOMALY DETECTION
# =========================================================

st.header("1. 🔍 Anomaly Detection")

st.caption(
    "Identify suspicious records and unusual patterns "
    "detected by the cleaning pipeline."
)

st.metric(
    "Total Anomaly Findings",
    len(anomaly_list),
)

if anomaly_list:

    anomaly_df = pd.DataFrame(anomaly_list)

    st.warning(
        "Suspicious records were identified. "
        "Review these findings before approving the dataset."
    )

    st.dataframe(
        anomaly_df,
        use_container_width=True,
        hide_index=True,
    )

    show_download_button(
        anomaly_df,
        "⬇ Download Anomaly Report",
        "anomaly_report.csv",
        "download_ai_anomaly_report",
    )

else:

    st.success(
        "No anomalies were detected by the configured checks."
    )


st.divider()


# =========================================================
# 2. DATA DRIFT DETECTION
# =========================================================

st.header("2. 📈 Data Drift Detection")

st.caption(
    "Compare the current dataset with its saved baseline "
    "to identify changes in data structure and distributions."
)


if not drift_result:

    st.info(
        "No drift comparison result was returned by the pipeline. "
        "Check that the drift detection node is integrated "
        "into LangGraph."
    )

else:

    drift_status = drift_result.get(
        "overall_status",
        "Unknown",
    )

    if drift_status == "High Drift":

        st.error(
            f"Drift Status: {drift_status}"
        )

    elif drift_status == "Medium Drift":

        st.warning(
            f"Drift Status: {drift_status}"
        )

    elif drift_status == "Low Drift":

        st.info(
            f"Drift Status: {drift_status}"
        )

    elif drift_status == "Baseline Not Found":

        st.info(
            "No baseline exists for this dataset yet. "
            "Create one using Baseline Management below."
        )

    else:

        st.info(
            f"Drift Status: {drift_status}"
        )

    if drift_status != "Baseline Not Found":

        drift_c1, drift_c2, drift_c3 = st.columns(3)

        drift_c1.metric(
            "Drift Issues",
            int(
                safe_number(
                    drift_result.get("total_drift_issues", 0)
                )
            ),
        )

        added_columns = drift_result.get(
            "added_columns",
            [],
        ) or []

        removed_columns = drift_result.get(
            "removed_columns",
            [],
        ) or []

        drift_c2.metric(
            "Added Columns",
            len(added_columns),
        )

        drift_c3.metric(
            "Removed Columns",
            len(removed_columns),
        )

        # ---------------------------------------------
        # DRIFT SEVERITY
        # ---------------------------------------------

        severity_counts = drift_result.get(
            "severity_counts",
            {},
        ) or {}

        if severity_counts:

            st.subheader("Drift Severity")

            severity_df = pd.DataFrame(
                list(severity_counts.items()),
                columns=["Severity", "Count"],
            )

            st.bar_chart(
                severity_df.set_index("Severity")
            )

        # ---------------------------------------------
        # DETAILED DRIFT FINDINGS
        # ---------------------------------------------

        drift_findings = drift_result.get(
            "drift_results",
            [],
        ) or []

        if drift_findings:

            st.subheader("Detailed Drift Findings")

            drift_df = pd.DataFrame(drift_findings)

            st.dataframe(
                drift_df,
                use_container_width=True,
                hide_index=True,
            )

            show_download_button(
                drift_df,
                "⬇ Download Drift Report",
                "data_drift_report.csv",
                "download_ai_drift_report",
            )

        else:

            st.success(
                "No significant column-level drift findings "
                "were returned."
            )

        # ---------------------------------------------
        # SCHEMA CHANGES
        # ---------------------------------------------

        if added_columns:

            st.warning(
                "Added columns: "
                + ", ".join(map(str, added_columns))
            )

        if removed_columns:

            st.warning(
                "Removed columns: "
                + ", ".join(map(str, removed_columns))
            )


st.divider()


# =========================================================
# 3. DRIFT RECOMMENDATIONS
# =========================================================

st.header("3. 💡 Drift Recommendations")

st.caption(
    "Review AI-generated actions for detected data drift."
)


if not drift_recommendations:

    st.info(
        "No drift recommendations are available. "
        "Run the cleaning pipeline with the drift recommendation "
        "agent integrated."
    )

else:

    recommendation_status = drift_recommendations.get(
        "overall_status",
        "Unknown",
    )

    recommendation_summary = drift_recommendations.get(
        "summary",
        "No recommendation summary available.",
    )

    recommendation_count = safe_number(
        drift_recommendations.get(
            "total_recommendations",
            0,
        )
    )

    requires_human_review = drift_recommendations.get(
        "requires_human_review",
        False,
    )

    st.info(recommendation_summary)

    rec1, rec2, rec3 = st.columns(3)

    rec1.metric(
        "Total Recommendations",
        int(recommendation_count),
    )

    rec2.metric(
        "Drift Status",
        recommendation_status,
    )

    rec3.metric(
        "Human Review Required",
        "Yes" if requires_human_review else "No",
    )

    # ---------------------------------------------
    # PRIORITY DISTRIBUTION
    # ---------------------------------------------

    priority_counts = drift_recommendations.get(
        "priority_counts",
        {},
    ) or {}

    if priority_counts:

        st.subheader("Recommendation Priority")

        priority_df = pd.DataFrame(
            list(priority_counts.items()),
            columns=["Priority", "Count"],
        )

        st.bar_chart(
            priority_df.set_index("Priority")
        )

    # ---------------------------------------------
    # RECOMMENDATION DETAILS
    # ---------------------------------------------

    recommendation_items = drift_recommendations.get(
        "recommendations",
        [],
    ) or []

    if recommendation_items:

        st.subheader("Recommended Actions")

        for index, recommendation in enumerate(
            recommendation_items,
            start=1,
        ):

            column_name = recommendation.get(
                "column",
                "Unknown column",
            )

            drift_type = recommendation.get(
                "drift_type",
                "Unknown drift",
            )

            priority = recommendation.get(
                "priority",
                "Normal",
            )

            with st.expander(
                f"{index}. {column_name} — "
                f"{drift_type} — {priority}"
            ):

                st.write(
                    "**Column:**",
                    column_name,
                )

                st.write(
                    "**Drift Type:**",
                    drift_type,
                )

                st.write(
                    "**Severity:**",
                    recommendation.get(
                        "severity",
                        "Not specified",
                    ),
                )

                st.write(
                    "**Priority:**",
                    priority,
                )

                st.write(
                    "**Baseline Value:**",
                    recommendation.get(
                        "baseline_value",
                        "Not available",
                    ),
                )

                st.write(
                    "**Current Value:**",
                    recommendation.get(
                        "current_value",
                        "Not available",
                    ),
                )

                st.write(
                    "**Change Percentage:**",
                    recommendation.get(
                        "change_pct",
                        "Not available",
                    ),
                )

                st.write(
                    "**Explanation:**",
                    recommendation.get(
                        "explanation",
                        "No explanation available.",
                    ),
                )

                st.write(
                    "**Possible Impact:**",
                    recommendation.get(
                        "possible_impact",
                        "No impact information available.",
                    ),
                )

                st.write(
                    "**Recommended Action:**",
                    recommendation.get(
                        "recommended_action",
                        "Further investigation required.",
                    ),
                )

                if recommendation.get(
                    "human_review_required",
                    False,
                ):

                    st.warning(
                        "Human review is required before "
                        "taking corrective action."
                    )

        recommendations_df = pd.DataFrame(
            recommendation_items
        )

        show_download_button(
            recommendations_df,
            "⬇ Download Drift Recommendations",
            "drift_recommendations.csv",
            "download_ai_drift_recommendations",
        )

    else:

        st.success(
            "No drift recommendations were generated."
        )


st.divider()


# =========================================================
# 4. BASELINE MANAGEMENT
# =========================================================

st.header("4. 🗂️ Baseline Management")

st.caption(
    "Create or update a reference baseline using the cleaned dataset. "
    "Future runs can compare against this baseline."
)


if not source_name:

    st.warning(
        "Dataset name is unavailable. "
        "Return to Quick Clean and upload your dataset."
    )

else:

    baseline_name = Path(
        str(source_name)
    ).stem

    try:

        load_baseline(baseline_name)

        baseline_exists = True

    except FileNotFoundError:

        baseline_exists = False

    except Exception as error:

        baseline_exists = False

        st.warning(
            f"Unable to check the existing baseline: {error}"
        )

    if baseline_exists:

        st.success(
            f"A baseline already exists for {baseline_name}."
        )

    else:

        st.info(
            f"No baseline has been saved for {baseline_name}."
        )

    st.warning(
        "Creating or updating a baseline changes the reference "
        "used by future drift comparisons. Review the dataset "
        "before proceeding."
    )

    if st.button(
        "Create / Update Baseline from Cleaned Dataset",
        type="primary",
        key="create_ai_drift_baseline",
    ):

        try:

            create_baseline(
                cleaned_df,
                baseline_name,
            )

            st.success(
                f"Baseline saved successfully for {baseline_name}."
            )

            st.info(
                "This baseline will be used when this dataset "
                "is processed again."
            )

        except Exception as error:

            st.error(
                f"Unable to create baseline: {error}"
            )


st.divider()


# =========================================================
# 5. ROOT CAUSE ANALYSIS
# =========================================================

st.header("5. 🧩 Root Cause Analysis")

st.caption(
    "Explore possible causes of detected data quality issues "
    "and review recommended corrective actions."
)


if not root_cause_result:

    st.info(
        "Root cause analysis is unavailable. "
        "Run the AI cleaning pipeline first."
    )

else:

    summary = root_summary

    findings = root_findings

    # ---------------------------------------------
    # ROOT CAUSE OVERVIEW
    # ---------------------------------------------

    st.subheader("Root Cause Overview")

    rca1, rca2, rca3 = st.columns(3)

    rca1.metric(
        "Total Findings",
        int(
            safe_number(
                summary.get("total_findings", len(findings))
            )
        ),
    )

    rca2.metric(
        "Affected Columns",
        int(
            safe_number(
                summary.get("affected_columns", 0)
            )
        ),
    )

    issue_counts = summary.get(
        "findings_by_issue",
        {},
    ) or {}

    rca3.metric(
        "Issue Types",
        len(issue_counts),
    )

    # ---------------------------------------------
    # FINDINGS BY SEVERITY
    # ---------------------------------------------

    st.subheader("Findings by Severity")

    severity_counts = summary.get(
        "findings_by_severity",
        {},
    ) or {}

    if severity_counts:

        severity_df = pd.DataFrame(
            list(severity_counts.items()),
            columns=["Severity", "Count"],
        )

        st.bar_chart(
            severity_df.set_index("Severity")
        )

    else:

        st.info(
            "No severity information is available."
        )

    # ---------------------------------------------
    # FINDINGS BY ISSUE TYPE
    # ---------------------------------------------

    st.subheader("Findings by Issue Type")

    if issue_counts:

        issue_df = pd.DataFrame(
            list(issue_counts.items()),
            columns=["Issue Type", "Count"],
        )

        st.dataframe(
            issue_df,
            use_container_width=True,
            hide_index=True,
        )

    else:

        st.info(
            "No issue types were identified."
        )

    # ---------------------------------------------
    # DETAILED ROOT CAUSE FINDINGS
    # ---------------------------------------------

    st.subheader("Detailed Root Cause Findings")

    try:

        root_cause_df = root_cause_report(
            root_cause_result
        )

        if root_cause_df is not None and not root_cause_df.empty:

            st.dataframe(
                root_cause_df,
                use_container_width=True,
                hide_index=True,
            )

            show_download_button(
                root_cause_df,
                "⬇ Download Root Cause Report",
                "root_cause_analysis_report.csv",
                "download_ai_root_cause_report",
            )

        else:

            st.info(
                "No detailed root cause findings were generated."
            )

    except Exception as error:

        st.error(
            f"Unable to prepare root cause report: {error}"
        )

    # ---------------------------------------------
    # CORRECTIVE ACTIONS
    # ---------------------------------------------

    if findings:

        st.subheader("Recommended Corrective Actions")

        for index, finding in enumerate(
            findings,
            start=1,
        ):

            column_name = finding.get(
                "column",
                "Unknown",
            )

            issue = finding.get(
                "issue",
                "Unknown issue",
            )

            with st.expander(
                f"{index}. {column_name} — {issue}"
            ):

                st.write(
                    "**Affected Row:**",
                    finding.get(
                        "row",
                        "Not specified",
                    ),
                )

                st.write(
                    "**Detected Value:**",
                    finding.get(
                        "value",
                        "Not specified",
                    ),
                )

                st.write(
                    "**Severity:**",
                    finding.get(
                        "severity",
                        "Not specified",
                    ),
                )

                st.write(
                    "**Possible Root Cause:**",
                    finding.get(
                        "possible_root_cause",
                        "Further investigation required.",
                    ),
                )

                st.write(
                    "**Recommended Action:**",
                    finding.get(
                        "recommended_action",
                        "Review the affected record.",
                    ),
                )

    else:

        st.success(
            "No root cause findings were generated."
        )


# =========================================================
# FOOTER
# =========================================================

st.divider()

st.caption(
    "AI Data Cleaning Platform | AI Insights | "
    "Anomaly Detection, Drift Detection and Root Cause Analysis"
)
