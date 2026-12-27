import os
import json
import math
from pathlib import Path
from io import BytesIO

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from src.agent import run_pipeline
from src.connectors import (
    save_outputs,
    save_audit_record,
    load_audit_history,
)
from src.quality_metrics import (
    calculate_quality_metrics,
    missing_value_report,
)
from src.quality_comparison import (
    compare_quality,
    comparison_table,
)
from src.issue_prioritization import (
    prioritize_issues,
    issue_summary,
)
from src.column_quality_agent import (
    analyze_column_quality,
    get_columns_needing_attention,
)
from src.root_cause_agent import root_cause_report
from src.approval import create_review_queue
from src.recommendation_agent import generate_recommendations
from src.monitoring import LOG_FILE
from src.drift_detection import (
    create_baseline,
    load_baseline,
)
from src.feedback import (
    save_feedback,
    get_feedback_summary,
)

from src.feedback_learning_agent import analyze_feedback


# =========================================================
# CONFIGURATION
# =========================================================

load_dotenv()

st.set_page_config(
    page_title="AI Data Cleaning Platform",
    page_icon="🤖",
    layout="wide",
)

ITEMS_PER_PAGE = 5


# =========================================================
# SESSION STATE
# =========================================================

defaults = {
    "raw_df": None,
"cleaned_df": None,
    "result": None,
    "review_df": None,
    "recommendations": None,
    "published": False,
    "outputs": None,
    "source_name": None,
    "config": None,
    "review_page": 1,
    "recommendation_page": 1,
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# =========================================================
# HELPER FUNCTIONS
# =========================================================

def paginate_dataframe(
    dataframe,
    page,
    page_size=ITEMS_PER_PAGE,
):
    total = len(dataframe)
    total_pages = max(1, math.ceil(total / page_size))
    page = max(1, min(page, total_pages))

    start = (page - 1) * page_size
    end = start + page_size

    return dataframe.iloc[start:end], total_pages, page


def status_count(dataframe, status):
    if dataframe is None or dataframe.empty:
        return 0

    if "decision" not in dataframe.columns:
        return 0

    return int(
        dataframe["decision"]
        .astype(str)
        .eq(status)
        .sum()
    )


def reset_results():
    st.session_state["result"] = None
    st.session_state["review_df"] = None
    st.session_state["recommendations"] = None
    st.session_state["published"] = False
    st.session_state["outputs"] = None
    st.session_state["config"] = None
    st.session_state["review_page"] = 1
    st.session_state["recommendation_page"] = 1
    st.session_state["raw_df"] = None
    st.session_state["cleaned_df"] = None


def load_config():
    config_path = Path("config.json")

    if not config_path.exists():
        raise FileNotFoundError(
            "config.json was not found in the project folder."
        )

    with config_path.open("r", encoding="utf-8") as file:
        config = json.load(file)

    if not isinstance(config, dict):
        raise ValueError(
            "config.json must contain a JSON object."
        )

    return config


# =========================================================
# MONITORING DASHBOARD HELPER FUNCTIONS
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
        with LOG_FILE.open(
            "r",
            encoding="utf-8",
        ) as file:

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
        st.error(
            f"Unable to read monitoring log: {error}"
        )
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
# APPLICATION HEADER
# =========================================================

st.title("🤖 AI Data Cleaning Platform")

st.caption(
    "Multi-Agent AI Data Quality System | "
    "Python + LangGraph + OpenAI + Streamlit"
)

st.divider()


# =========================================================
# SIDEBAR
# =========================================================

st.sidebar.title("⚙️ Settings")

llm_enabled = st.sidebar.toggle(
    "Enable AI Intelligence",
    value=True,
)

st.sidebar.markdown("---")
st.sidebar.markdown("### Dashboard Navigation")

st.sidebar.markdown(
    """
    - [Upload Dataset](#1-upload-dataset)
    - [Data Profiling](#2-data-profiling)
    - [AI Cleaning](#3-ai-data-cleaning)
    - [Quality Analytics](#4-data-quality-analytics)
    - [Cleaned Dataset](#5-cleaned-dataset)
    - [Anomaly Detection](#6-anomaly-detection)
    - [Data Drift Detection](#6b-data-drift-detection)
    - [Root Cause Analysis](#6a-root-cause-analysis)
    - [Validation](#7-data-validation)
    - [Issue Prioritization](#7a-data-quality-issue-prioritization)
    - [Column Quality](#column-level-data-quality-analysis)
    - [Human Approval](#8-record-level-human-approval)
    - [AI Recommendations](#9-ai-correction-recommendations)
    - [Feedback Analytics](#9a-recommendation-feedback-analytics)
    - [Feedback Learning](#9b-feedback-based-learning)
    - [Publication](#10-final-dataset-publication)
    - [Monitoring Dashboard](#12-monitoring-dashboard)
    - [Audit History](#13-audit-history-dashboard)
    """
)

st.sidebar.markdown("---")

st.sidebar.info(
    """
    **Available features**

    - Data profiling
    - AI-powered cleaning
    - Data validation
    - Anomaly detection
    - Data drift detection
    - Drift recommendations
    - Root cause analysis
    - Human approval
    - AI recommendations
    - Data quality analytics
    - Issue prioritization
    - Column-level quality analysis
    - Quality comparison
    - Pipeline monitoring
    - Audit history
    """
)

if st.sidebar.button("Reset Application"):
    reset_results()
    st.session_state["source_name"] = None
    st.rerun()


# =========================================================
# 1. DATA UPLOAD
# =========================================================

st.header("1. Upload Dataset")

uploaded_file = st.file_uploader(
    "Choose CSV or Excel file",
    type=["csv", "xlsx", "xls"],
)

if uploaded_file is not None:

    try:

        # -------------------------------------------------
        # READ DATASET
        # -------------------------------------------------

        if uploaded_file.name.lower().endswith(".csv"):
            raw_df = pd.read_csv(uploaded_file)
        else:
            raw_df = pd.read_excel(uploaded_file)

        current_source = uploaded_file.name
        st.session_state["raw_df"] = raw_df.copy()

        if st.session_state["source_name"] != current_source:
            reset_results()
            st.session_state["source_name"] = current_source

        st.success("Dataset uploaded successfully!")

        with st.expander(
            "Preview Original Dataset",
            expanded=False,
        ):
            st.dataframe(
                raw_df.head(50),
                use_container_width=True,
            )

            st.write("Dataset shape:", raw_df.shape)

        # =================================================
        # 2. DATA PROFILING
        # =================================================

        st.header("2. Data Profiling")

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Total Rows", len(raw_df))
        c2.metric("Total Columns", len(raw_df.columns))

        c3.metric(
            "Missing Values",
            int(raw_df.isna().sum().sum()),
        )

        c4.metric(
            "Duplicate Rows",
            int(raw_df.duplicated().sum()),
        )

        with st.expander("View Detailed Column Profile"):

            profile_table = pd.DataFrame({
                "Column": raw_df.columns,
                "Data Type": raw_df.dtypes.astype(str).values,
                "Missing Values": raw_df.isna().sum().values,
                "Unique Values": raw_df.nunique().values,
            })

            st.dataframe(
                profile_table,
                use_container_width=True,
            )

        # =================================================
        # 3. RUN AI CLEANING
        # =================================================

        st.header("3. AI Data Cleaning")

        if st.button(
            "🚀 Run AI Cleaning Agents",
            type="primary",
        ):

            try:

                config = load_config()

                config["llm_enabled"] = (
                    llm_enabled
                    and bool(os.getenv("OPENAI_API_KEY"))
                )

                # Configure dataset drift detection.
                config["drift_detection"] = {
                    "enabled": True,
                    "baseline_name": Path(
                        current_source
                    ).stem,
                }

                with st.spinner(
                    "Running LangGraph multi-agent workflow..."
                ):

                    result = run_pipeline(
                        raw_df,
                        config,
                    )

                st.session_state["result"] = result
                st.session_state["cleaned_df"] = result["cleaned_df"].copy()
                st.session_state["config"] = config
                st.session_state["review_df"] = None
                st.session_state["recommendations"] = None
                st.session_state["published"] = False
                st.session_state["outputs"] = None
                st.session_state["review_page"] = 1
                st.session_state["recommendation_page"] = 1

                st.success(
                    "AI cleaning workflow completed!"
                )

            except Exception as error:
                st.error(f"Cleaning error: {error}")

        # =================================================
        # DISPLAY RESULTS
        # =================================================

        if st.session_state["result"] is not None:

            result = st.session_state["result"]
            cleaned_df = result["cleaned_df"]
            validation = result["validation"]

            anomalies = result.get("anomalies", {})
            anomaly_list = anomalies.get("anomalies", [])

            config = st.session_state.get("config") or {}

            quality_rules = (
                config.get("cleaning", {})
                .get("quality_rules", {})
            )

            # =================================================
            # 4. QUALITY ANALYTICS
            # =================================================

            st.divider()
            st.header("4. Data Quality Analytics")

            before = calculate_quality_metrics(
                raw_df,
                quality_rules,
            )

            after = calculate_quality_metrics(
                cleaned_df,
                quality_rules,
            )

            m1, m2, m3, m4 = st.columns(4)

            m1.metric(
                "Quality Score",
                f"{after['quality_score']}%",
                delta=(
                    f"{after['quality_score'] - before['quality_score']:.2f}%"
                ),
            )

            m2.metric(
                "Completeness",
                f"{after['completeness']}%",
            )

            m3.metric(
                "Uniqueness",
                f"{after['uniqueness']}%",
            )

            m4.metric(
                "Validity",
                f"{after['validity']}%",
            )

            comparison = pd.DataFrame(
                {
                    "Before Cleaning": [
                        before["completeness"],
                        before["uniqueness"],
                        before["validity"],
                        before["consistency"],
                    ],
                    "After Cleaning": [
                        after["completeness"],
                        after["uniqueness"],
                        after["validity"],
                        after["consistency"],
                    ],
                },
                index=[
                    "Completeness",
                    "Uniqueness",
                    "Validity",
                    "Consistency",
                ],
            )

            st.subheader("Before vs After")
            st.bar_chart(comparison)

            with st.expander("View Missing Value Analysis"):

                missing_report = missing_value_report(raw_df)

                st.dataframe(
                    missing_report,
                    use_container_width=True,
                )

                if not missing_report.empty:
                    st.bar_chart(
                        missing_report.set_index("Column")[
                            "Missing Percentage"
                        ]
                    )

            # =================================================
            # QUALITY COMPARISON AGENT
            # =================================================

            st.subheader("Data Quality Comparison Agent")

            comparison_result = compare_quality(
                raw_df,
                cleaned_df,
                quality_rules,
            )

            st.metric(
                "Overall Quality Improvement",
                (
                    f"{comparison_result['overall_improvement']:+.2f} "
                    "percentage points"
                ),
            )

            st.info(comparison_result["summary"])

            comparison_df = comparison_table(comparison_result)

            st.dataframe(
                comparison_df,
                use_container_width=True,
                hide_index=True,
            )

            with st.expander("View Cleaning Impact Analysis"):

                st.write(
                    "Rows removed:",
                    comparison_result["removed_rows"],
                )

                st.write(
                    "Columns removed:",
                    comparison_result["removed_columns"],
                )

                st.write(
                    "Columns added:",
                    comparison_result["added_columns"],
                )

                st.write(
                    "Additional missing values introduced:",
                    comparison_result["introduced_missing_values"],
                )

                if comparison_result["regressions"]:

                    st.warning(
                        "Some quality dimensions declined."
                    )

                    st.dataframe(
                        pd.DataFrame(
                            comparison_result["regressions"]
                        ),
                        use_container_width=True,
                    )

                else:
                    st.success(
                        "No measured quality dimension declined."
                    )

            # =================================================
            # 5. CLEANED DATASET
            # =================================================

            st.header("5. Cleaned Dataset")

            st.caption(
                f"Cleaned dataset contains {len(cleaned_df)} rows "
                f"and {len(cleaned_df.columns)} columns."
            )

            with st.expander("Preview Cleaned Dataset"):
                st.dataframe(
                    cleaned_df.head(100),
                    use_container_width=True,
                )

            # =================================================
            # 6. ANOMALY DETECTION
            # =================================================

            st.header("6. Anomaly Detection")

            st.metric(
                "Total Anomaly Findings",
                len(anomaly_list),
            )

            if anomaly_list:

                anomaly_df = pd.DataFrame(anomaly_list)

                with st.expander(
                    "View Detected Anomalies",
                    expanded=False,
                ):

                    st.warning(
                        "Suspicious records require investigation."
                    )

                    st.dataframe(
                        anomaly_df,
                        use_container_width=True,
                    )

            else:
                st.success(
                    "No anomalies detected by configured checks."
                )
                        # =================================================
            # 6B. DATA DRIFT DETECTION
            # =================================================

            st.header("6B. Data Drift Detection")

            drift_result = result.get("drift_result", {})

            if not drift_result:

                st.info(
                    "No drift comparison result was returned by "
                    "the pipeline. The LangGraph drift node must "
                    "be integrated to enable automatic comparisons."
                )

            else:

                drift_status = drift_result.get(
                    "overall_status",
                    "Unknown",
                )

                if drift_status == "High Drift":
                    st.error(f"Drift Status: {drift_status}")

                elif drift_status == "Medium Drift":
                    st.warning(f"Drift Status: {drift_status}")

                elif drift_status == "Low Drift":
                    st.info(f"Drift Status: {drift_status}")

                elif drift_status == "Baseline Not Found":
                    st.info(
                        "No baseline exists for this dataset yet. "
                        "Create one below."
                    )

                else:
                    st.success(f"Drift Status: {drift_status}")

                if drift_status != "Baseline Not Found":

                    drift_c1, drift_c2, drift_c3 = st.columns(3)

                    drift_c1.metric(
                        "Drift Issues",
                        drift_result.get(
                            "total_drift_issues",
                            0,
                        ),
                    )

                    drift_c2.metric(
                        "Added Columns",
                        len(
                            drift_result.get(
                                "added_columns",
                                [],
                            )
                        ),
                    )

                    drift_c3.metric(
                        "Removed Columns",
                        len(
                            drift_result.get(
                                "removed_columns",
                                [],
                            )
                        ),
                    )

                    severity_counts = drift_result.get(
                        "severity_counts",
                        {},
                    )

                    if severity_counts:

                        st.subheader("Drift Severity")

                        severity_df = pd.DataFrame(
                            list(severity_counts.items()),
                            columns=["Severity", "Count"],
                        )

                        st.bar_chart(
                            severity_df.set_index("Severity")
                        )

                    drift_findings = drift_result.get(
                        "drift_results",
                        [],
                    )

                    if drift_findings:

                        st.subheader("Detailed Drift Findings")

                        drift_df = pd.DataFrame(drift_findings)

                        st.dataframe(
                            drift_df,
                            use_container_width=True,
                            hide_index=True,
                        )

                        st.download_button(
                            "Download Drift Report",
                            data=drift_df.to_csv(
                                index=False
                            ).encode("utf-8"),
                            file_name="data_drift_report.csv",
                            mime="text/csv",
                            key="download_drift_report",
                        )

                    else:
                        st.success(
                            "No significant column-level drift detected."
                        )

                    if drift_result.get("added_columns"):
                        st.warning(
                            "Added columns: "
                            + ", ".join(
                                drift_result["added_columns"]
                            )
                        )

                    if drift_result.get("removed_columns"):
                        st.warning(
                            "Removed columns: "
                            + ", ".join(
                                drift_result["removed_columns"]
                            )
                        )

            # =================================================
            # 6C. DRIFT RECOMMENDATIONS
            # =================================================

            st.subheader("Drift Recommendations")

            drift_recommendations = result.get(
                "drift_recommendations",
                {},
            )

            if not drift_recommendations:

                st.info(
                    "No drift recommendations are available. "
                    "Run the cleaning pipeline with the drift "
                    "recommendation agent integrated."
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

                recommendation_count = drift_recommendations.get(
                    "total_recommendations",
                    0,
                )

                requires_human_review = drift_recommendations.get(
                    "requires_human_review",
                    False,
                )

                st.write(recommendation_summary)

                dr1, dr2, dr3 = st.columns(3)

                dr1.metric(
                    "Total Recommendations",
                    recommendation_count,
                )

                dr2.metric(
                    "Drift Status",
                    recommendation_status,
                )

                dr3.metric(
                    "Human Review Required",
                    "Yes" if requires_human_review else "No",
                )

                priority_counts = drift_recommendations.get(
                    "priority_counts",
                    {},
                )

                if priority_counts:

                    st.subheader("Recommendation Priority")

                    priority_df = pd.DataFrame(
                        list(priority_counts.items()),
                        columns=["Priority", "Count"],
                    )

                    st.bar_chart(
                        priority_df.set_index("Priority")
                    )

                recommendation_items = drift_recommendations.get(
                    "recommendations",
                    [],
                )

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
                                    "Human review is required "
                                    "before taking corrective action."
                                )

                    drift_recommendations_df = pd.DataFrame(
                        recommendation_items
                    )

                    st.download_button(
                        "Download Drift Recommendations",
                        data=drift_recommendations_df.to_csv(
                            index=False
                        ).encode("utf-8"),
                        file_name="drift_recommendations.csv",
                        mime="text/csv",
                        key="download_drift_recommendations",
                    )

                else:

                    st.success(
                        "No drift recommendations were generated."
                    )

            # -------------------------------------------------
            # BASELINE MANAGEMENT
            # -------------------------------------------------

            st.subheader("Baseline Management")

            baseline_name = Path(
                st.session_state["source_name"]
            ).stem

            try:
                load_baseline(baseline_name)
                baseline_exists = True

            except FileNotFoundError:
                baseline_exists = False

            if baseline_exists:
                st.info(
                    f"A baseline already exists for {baseline_name}."
                )

            else:
                st.info(
                    f"No baseline has been saved for {baseline_name}."
                )

            if st.button(
                "Create / Update Baseline from Cleaned Dataset",
                key="create_drift_baseline",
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

            # =================================================
            # 6A. ROOT CAUSE ANALYSIS
            # =================================================

            st.header("6A. Root Cause Analysis")

            root_cause_result = result.get(
                "root_cause_result",
                {},
            )

            if root_cause_result:

                summary = root_cause_result.get("summary", {})
                findings = root_cause_result.get("findings", [])

                st.subheader("Root Cause Overview")

                rca1, rca2, rca3 = st.columns(3)

                rca1.metric(
                    "Total Findings",
                    summary.get("total_findings", 0),
                )

                rca2.metric(
                    "Affected Columns",
                    summary.get("affected_columns", 0),
                )

                rca3.metric(
                    "Issue Types",
                    len(summary.get("findings_by_issue", {})),
                )

                st.subheader("Findings by Severity")

                severity_counts = summary.get(
                    "findings_by_severity",
                    {},
                )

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
                        "No severity information available."
                    )

                st.subheader("Findings by Issue Type")

                issue_counts = summary.get(
                    "findings_by_issue",
                    {},
                )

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
                    st.info("No issue types identified.")

                st.subheader("Detailed Root Cause Findings")

                root_cause_df = root_cause_report(root_cause_result)

                if not root_cause_df.empty:

                    st.dataframe(
                        root_cause_df,
                        use_container_width=True,
                        hide_index=True,
                    )

                    st.subheader("Recommended Corrective Actions")

                    for index, finding in enumerate(findings):

                        column_name = finding.get(
                            "column",
                            "Unknown",
                        )

                        issue = finding.get(
                            "issue",
                            "Unknown issue",
                        )

                        with st.expander(
                            f"{index + 1}. {column_name} — {issue}"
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

                    st.download_button(
                        "Download Root Cause Report",
                        data=root_cause_df.to_csv(
                            index=False
                        ).encode("utf-8"),
                        file_name="root_cause_analysis_report.csv",
                        mime="text/csv",
                    )

                else:
                    st.success(
                        "No root cause findings were generated."
                    )

            else:
                st.info(
                    "Root cause analysis is unavailable. "
                    "Run the AI cleaning pipeline first."
                )
                        # =================================================
            # 7. DATA VALIDATION
            # =================================================

            st.header("7. Data Validation")

            if validation.get("passed", False):
                st.success("Basic validation passed.")

            else:
                st.error("Validation errors detected.")

            with st.expander("View Validation Details"):

                for error in validation.get("errors", []):
                    st.error(error)

                for warning in validation.get("warnings", []):
                    st.warning(warning)

                for issue in validation.get("business_issues", []):
                    st.warning(
                        f"{issue['issue']}: {issue['count']} records"
                    )

            # =================================================
            # 7A. DATA QUALITY ISSUE PRIORITIZATION
            # =================================================

            st.header("7A. Data Quality Issue Prioritization")

            priority_report = prioritize_issues(
                anomalies,
                validation,
            )

            priority_summary = issue_summary(priority_report)

            p1, p2, p3, p4, p5 = st.columns(5)

            p1.metric(
                "Total Issues",
                priority_summary["total_issues"],
            )

            p2.metric(
                "Critical",
                priority_summary["critical"],
            )

            p3.metric(
                "High",
                priority_summary["high"],
            )

            p4.metric(
                "Medium",
                priority_summary["medium"],
            )

            p5.metric(
                "Low",
                priority_summary["low"],
            )

            if priority_report.empty:

                st.success(
                    "No quality issues require prioritization."
                )

            else:

                with st.expander(
                    "View Prioritized Data Quality Issues",
                    expanded=False,
                ):

                    st.dataframe(
                        priority_report,
                        use_container_width=True,
                        hide_index=True,
                    )

                    st.download_button(
                        "Download Priority Report",
                        data=priority_report.to_csv(
                            index=False
                        ).encode("utf-8"),
                        file_name="data_quality_priority_report.csv",
                        mime="text/csv",
                    )

            # =================================================
            # 7B. COLUMN-LEVEL DATA QUALITY ANALYSIS
            # =================================================

            st.header("Column-Level Data Quality Analysis")

            try:

                column_report, column_summary = analyze_column_quality(
                    cleaned_df,
                    quality_rules,
                )

                st.subheader("Column Quality Overview")

                col1, col2, col3, col4 = st.columns(4)

                col1.metric(
                    "Total Columns",
                    column_summary["total_columns"],
                )

                col2.metric(
                    "Healthy",
                    column_summary["healthy_columns"],
                )

                col3.metric(
                    "Needs Attention",
                    column_summary["attention_columns"],
                )

                col4.metric(
                    "Critical",
                    column_summary["critical_columns"],
                )

                st.subheader("Individual Column Quality")

                st.dataframe(
                    column_report,
                    use_container_width=True,
                    hide_index=True,
                )

                st.subheader("Columns Requiring Attention")

                attention_report = get_columns_needing_attention(
                    column_report
                )

                if attention_report.empty:

                    st.success(
                        "All assessed columns are healthy!"
                    )

                else:

                    st.warning(
                        f"{len(attention_report)} columns need attention."
                    )

                    st.dataframe(
                        attention_report,
                        use_container_width=True,
                        hide_index=True,
                    )

            except Exception as error:

                st.error(
                    f"Column quality analysis failed: {error}"
                )

            # =================================================
            # 8. RECORD-LEVEL HUMAN APPROVAL
            # =================================================

            st.header("8. Record-Level Human Approval")

            if st.session_state["review_df"] is None:

                st.session_state["review_df"] = create_review_queue(
                    anomalies
                )

            review_df = st.session_state["review_df"]

            if review_df.empty:

                st.success(
                    "No records require manual review."
                )

            else:

                approved_count = status_count(
                    review_df,
                    "Approved",
                )

                pending_count = status_count(
                    review_df,
                    "Pending",
                )

                rejected_count = status_count(
                    review_df,
                    "Rejected",
                )

                investigate_count = status_count(
                    review_df,
                    "Investigate",
                )

                st.caption(
                    f"{len(review_df)} records require review. "
                    "Open the section below to inspect them."
                )

                rc1, rc2, rc3, rc4 = st.columns(4)

                rc1.metric("Approved", approved_count)
                rc2.metric("Pending", pending_count)
                rc3.metric("Investigate", investigate_count)
                rc4.metric("Rejected", rejected_count)

                with st.expander(
                    "📋 Open Record Review Centre",
                    expanded=False,
                ):

                    filter_status = st.selectbox(
                        "Filter records by status",
                        [
                            "All",
                            "Pending",
                            "Approved",
                            "Rejected",
                            "Investigate",
                        ],
                        key="review_status_filter",
                    )

                    if filter_status == "All":
                        filtered_reviews = review_df.copy()

                    else:
                        filtered_reviews = review_df[
                            review_df["decision"] == filter_status
                        ].copy()

                    st.write(
                        f"Showing {len(filtered_reviews)} matching records."
                    )

                    if filtered_reviews.empty:

                        st.info(
                            "No records match this filter."
                        )

                    else:

                        (
                            page_data,
                            total_pages,
                            current_page,
                        ) = paginate_dataframe(
                            filtered_reviews,
                            st.session_state["review_page"],
                        )

                        if current_page != st.session_state["review_page"]:
                            st.session_state["review_page"] = current_page

                        st.caption(
                            f"Page {current_page} of {total_pages}"
                        )

                        for idx, record in page_data.iterrows():

                            with st.expander(
                                f"Row {record['row']} | "
                                f"{record['reason']} | "
                                f"{record['severity']}"
                            ):

                                st.write(
                                    "Column:",
                                    record["column"],
                                )

                                st.write(
                                    "Value:",
                                    record["value"],
                                )

                                options = [
                                    "Pending",
                                    "Approved",
                                    "Rejected",
                                    "Investigate",
                                ]

                                current_decision = record["decision"]

                                decision = st.selectbox(
                                    "Decision",
                                    options,
                                    index=(
                                        options.index(current_decision)
                                        if current_decision in options
                                        else 0
                                    ),
                                    key=f"decision_{idx}",
                                )

                                comment = st.text_input(
                                    "Reviewer comment",
                                    value=record["reviewer_comment"],
                                    key=f"comment_{idx}",
                                )

                                if st.button(
                                    "Save decision",
                                    key=f"save_{idx}",
                                ):

                                    updated = (
                                        st.session_state["review_df"].copy()
                                    )

                                    updated.loc[idx, "decision"] = decision
                                    updated.loc[idx, "reviewer_comment"] = comment

                                    st.session_state["review_df"] = updated

                                    st.success("Decision saved!")
                                    st.rerun()

                        pc1, pc2, pc3 = st.columns([1, 2, 1])

                        if pc1.button(
                            "⬅ Previous",
                            disabled=current_page <= 1,
                            key="review_previous",
                        ):

                            st.session_state["review_page"] = (
                                current_page - 1
                            )

                            st.rerun()

                        pc2.markdown(
                            f"<div style='text-align:center'>"
                            f"Page {current_page} / {total_pages}"
                            f"</div>",
                            unsafe_allow_html=True,
                        )

                        if pc3.button(
                            "Next ➡",
                            disabled=current_page >= total_pages,
                            key="review_next",
                        ):

                            st.session_state["review_page"] = (
                                current_page + 1
                            )

                            st.rerun()

                    st.divider()
                    st.subheader("Review Summary")

                    summary_df = (
                        st.session_state["review_df"]["decision"]
                        .value_counts()
                        .rename_axis("Decision")
                        .reset_index(name="Records")
                    )

                    st.dataframe(
                        summary_df,
                        use_container_width=True,
                        hide_index=True,
                    )

                    st.download_button(
                        "⬇ Download Review Decisions",
                        data=st.session_state["review_df"].to_csv(
                            index=False
                        ).encode("utf-8"),
                        file_name="review_decisions.csv",
                        mime="text/csv",
                    )
                        # =================================================
            # 9. AI CORRECTION RECOMMENDATIONS
            # =================================================

            st.header("9. AI Correction Recommendations")

            recommendations = st.session_state["recommendations"]

            if st.button(
                "🧠 Generate AI Recommendations",
                type="primary",
            ):

                try:

                    with st.spinner(
                        "AI is analyzing detected issues..."
                    ):

                        recommendations = generate_recommendations(
                            anomalies,
                            result["profile"],
                        )

                    st.session_state["recommendations"] = recommendations
                    st.session_state["recommendation_page"] = 1

                    st.success("Recommendations generated!")
                    st.rerun()

                except Exception as error:

                    st.error(
                        f"Recommendation error: {error}"
                    )

            recommendations = st.session_state["recommendations"]

            if recommendations is None:

                st.info(
                    "Generate AI recommendations to review "
                    "suggested corrections."
                )

            elif not recommendations:

                st.success("No recommendations generated.")

            else:

                rec_df = pd.DataFrame(recommendations)

                total_recommendations = len(rec_df)

                high_count = int(
                    (rec_df["confidence"] >= 0.75).sum()
                )

                medium_count = int(
                    (
                        (rec_df["confidence"] >= 0.40)
                        & (rec_df["confidence"] < 0.75)
                    ).sum()
                )

                low_count = int(
                    (rec_df["confidence"] < 0.40).sum()
                )

                st.caption(
                    f"{total_recommendations} recommendations generated. "
                    "Open the recommendation centre to inspect them."
                )

                ac1, ac2, ac3, ac4 = st.columns(4)

                ac1.metric("Total", total_recommendations)
                ac2.metric("High Confidence", high_count)
                ac3.metric("Medium Confidence", medium_count)
                ac4.metric("Low Confidence", low_count)

                with st.expander(
                    "🧠 Open AI Recommendation Centre",
                    expanded=False,
                ):

                    recommendation_filter = st.selectbox(
                        "Filter recommendations",
                        [
                            "All",
                            "High Confidence",
                            "Medium Confidence",
                            "Low Confidence",
                        ],
                        key="recommendation_status_filter",
                    )

                    if recommendation_filter == "High Confidence":

                        filtered_recommendations = rec_df[
                            rec_df["confidence"] >= 0.75
                        ]

                    elif recommendation_filter == "Medium Confidence":

                        filtered_recommendations = rec_df[
                            (rec_df["confidence"] >= 0.40)
                            & (rec_df["confidence"] < 0.75)
                        ]

                    elif recommendation_filter == "Low Confidence":

                        filtered_recommendations = rec_df[
                            rec_df["confidence"] < 0.40
                        ]

                    else:
                        filtered_recommendations = rec_df

                    filtered_recommendations = (
                        filtered_recommendations.reset_index(drop=True)
                    )

                    st.write(
                        f"{len(filtered_recommendations)} recommendations "
                        "match this filter."
                    )

                    if filtered_recommendations.empty:

                        st.info(
                            "No recommendations match this filter."
                        )

                    else:

                        (
                            rec_page_data,
                            rec_total_pages,
                            rec_current_page,
                        ) = paginate_dataframe(
                            filtered_recommendations,
                            st.session_state["recommendation_page"],
                        )

                        st.session_state["recommendation_page"] = (
                            rec_current_page
                        )

                        st.caption(
                            f"Page {rec_current_page} "
                            f"of {rec_total_pages}"
                        )

                        for index, recommendation in rec_page_data.iterrows():

                            confidence = float(
                                recommendation["confidence"]
                            )

                            if confidence >= 0.75:
                                confidence_label = "High confidence"

                            elif confidence >= 0.40:
                                confidence_label = "Medium confidence"

                            else:
                                confidence_label = "Low confidence"

                            with st.expander(
                                f"Recommendation {index + 1} | "
                                f"{confidence_label}"
                            ):

                                st.write(
                                    "**Issue:**",
                                    recommendation["issue"],
                                )

                                st.write(
                                    "**Recommended action:**",
                                    recommendation["recommended_action"],
                                )

                                st.write(
                                    "**Suggested value:**",
                                    recommendation.get("suggested_value"),
                                )

                                st.write(
                                    "**Explanation:**",
                                    recommendation["explanation"],
                                )

                                st.metric(
                                    "AI Confidence",
                                    f"{confidence * 100:.0f}%",
                                )

                                st.warning(
                                    "Human approval is required before "
                                    "applying corrections."
                                )
                                st.divider()
                                st.markdown("**Rate this recommendation**")

                                feedback_key = f"recommendation_feedback_{index}"

                                feedback_choice = st.radio(
                                    "Was this recommendation helpful?",
                                    ["Helpful", "Not Helpful"],
                                    horizontal=True,
                                    key=f"{feedback_key}_choice",
                                )

                                feedback_comments = st.text_area(
                                    "Feedback comments (optional)",
                                    key=f"{feedback_key}_comments",
                                    placeholder="Tell us why this recommendation was helpful or not helpful.",
                                )

                                if st.button(
                                    "Submit Feedback",
                                    key=f"{feedback_key}_submit",
                                ):
                                    try:
                                        save_feedback(
                                            dataset_name=st.session_state["source_name"],
                                            column_name=str(
                                                recommendation.get("column", "Not specified")
                                            ),
                                            recommendation=str(
                                                recommendation.get("recommended_action", "")
                                            ),
                                            helpful=(feedback_choice == "Helpful"),
                                            comments=feedback_comments,
                                        )

                                        st.success("Your feedback has been saved successfully!")

                                    except Exception as error:
                                        st.error(f"Unable to save feedback: {error}")

                        rpc1, rpc2, rpc3 = st.columns([1, 2, 1])

                        if rpc1.button(
                            "⬅ Previous",
                            disabled=rec_current_page <= 1,
                            key="recommendation_previous",
                        ):

                            st.session_state["recommendation_page"] = (
                                rec_current_page - 1
                            )

                            st.rerun()

                        rpc2.markdown(
                            f"<div style='text-align:center'>"
                            f"Page {rec_current_page} / {rec_total_pages}"
                            f"</div>",
                            unsafe_allow_html=True,
                        )

                        if rpc3.button(
                            "Next ➡",
                            disabled=rec_current_page >= rec_total_pages,
                            key="recommendation_next",
                        ):

                            st.session_state["recommendation_page"] = (
                                rec_current_page + 1
                            )

                            st.rerun()

            # =================================================
            # 9A. USER FEEDBACK ANALYTICS
            # =================================================

            st.header("9A. Recommendation Feedback Analytics")

            try:
                feedback_summary = get_feedback_summary()

                feedback_col1, feedback_col2, feedback_col3 = st.columns(3)

                feedback_col1.metric(
                    "Total Feedback",
                    feedback_summary["total_feedback"],
                )

                feedback_col2.metric(
                    "Helpful",
                    feedback_summary["helpful_count"],
                )

                feedback_col3.metric(
                    "Helpful Percentage",
                    f"{feedback_summary['helpful_percentage']}%",
                )

                st.caption(
                    f"Not Helpful: {feedback_summary['not_helpful_count']}"
                )

            except Exception as error:
                st.error(f"Unable to load feedback analytics: {error}")


            # =================================================
            # 9B. FEEDBACK-BASED LEARNING
            # =================================================

            st.header("9B. Feedback-Based Learning")

            st.caption(
                "Analyse user feedback to identify recommendation "
                "patterns and improvement opportunities."
            )

            try:
                learning_result = analyze_feedback()

                if learning_result["status"] == "No Feedback Available":

                    st.info(
                        "No feedback is available for learning analysis yet. "
                        "Submit feedback on AI recommendations first."
                    )

                else:
                    st.subheader("Learning Analysis Overview")

                    lc1, lc2, lc3, lc4 = st.columns(4)

                    lc1.metric(
                        "Total Feedback",
                        learning_result["total_feedback"],
                    )

                    lc2.metric(
                        "Helpful",
                        learning_result["helpful_count"],
                    )

                    lc3.metric(
                        "Not Helpful",
                        learning_result["not_helpful_count"],
                    )

                    lc4.metric(
                        "Helpful Percentage",
                        f"{learning_result['helpful_percentage']}%",
                    )

                    st.divider()

                    # Recommendation patterns
                    st.subheader("Recommendation Pattern Analysis")

                    patterns = learning_result.get("patterns", [])

                    if patterns:
                        patterns_df = pd.DataFrame(patterns)

                        st.dataframe(
                            patterns_df,
                            use_container_width=True,
                            hide_index=True,
                        )

                        st.download_button(
                            "Download Recommendation Pattern Report",
                            data=patterns_df.to_csv(
                                index=False
                            ).encode("utf-8"),
                            file_name="feedback_pattern_analysis.csv",
                            mime="text/csv",
                            key="download_feedback_patterns",
                        )

                        needs_improvement = [
                            item for item in patterns
                            if item["finding"] == "Needs Improvement"
                        ]

                        if needs_improvement:
                            st.warning(
                                f"{len(needs_improvement)} recommendation "
                                "pattern(s) need improvement."
                            )
                        else:
                            st.success(
                                "No repeated recommendation patterns "
                                "currently require improvement."
                            )

                    else:
                        st.info(
                            "More feedback is needed to identify repeated "
                            "recommendation patterns."
                        )

                    st.divider()

                    # Column-level feedback insights
                    st.subheader("Column-Level Feedback Insights")

                    column_insights = learning_result.get(
                        "column_insights",
                        [],
                    )

                    if column_insights:
                        column_df = pd.DataFrame(column_insights)

                        st.dataframe(
                            column_df,
                            use_container_width=True,
                            hide_index=True,
                        )

                        st.download_button(
                            "Download Column Feedback Report",
                            data=column_df.to_csv(
                                index=False
                            ).encode("utf-8"),
                            file_name="column_feedback_analysis.csv",
                            mime="text/csv",
                            key="download_column_feedback",
                        )

                    else:
                        st.info(
                            "No column-level feedback insights available."
                        )

                    st.divider()

                    # Learning insights
                    st.subheader("Learning Insights")

                    for insight in learning_result.get(
                        "learning_insights",
                        [],
                    ):
                        st.info(insight)

                    st.caption(
                        "These insights support human review and future "
                        "recommendation improvements. The agent does not "
                        "automatically retrain or modify the AI model."
                    )

                    # Refresh analysis
                    if st.button(
                        "Refresh Feedback Learning Analysis",
                        key="refresh_feedback_learning",
                    ):
                        st.rerun()

            except Exception as error:
                st.error(
                    f"Feedback learning analysis failed: {error}"
                )



            # =================================================
            # 10. FINAL DATASET PUBLICATION
            # =================================================

            st.header("10. Final Dataset Publication")

            st.info(
                "Review anomalies and recommendations before "
                "publishing the candidate dataset."
            )

            review_df = st.session_state["review_df"]

            unresolved = (
                review_df is not None
                and not review_df.empty
                and review_df["decision"].isin(
                    ["Pending", "Investigate"]
                ).any()
            )

            rejected = (
                review_df is not None
                and not review_df.empty
                and review_df["decision"].eq("Rejected").any()
            )

            if not validation.get("passed", False):

                st.error(
                    "Publication blocked: validation errors exist."
                )

            elif unresolved or rejected:

                st.warning(
                    "Resolve all pending, investigation and rejected "
                    "review items before publication."
                )

                st.caption(
                    f"Pending: {status_count(review_df, 'Pending')} | "
                    f"Investigation: {status_count(review_df, 'Investigate')} | "
                    f"Rejected: {status_count(review_df, 'Rejected')}"
                )

            else:

                st.success(
                    "All review items have been approved."
                )

                if st.button(
                    "✅ Approve and Publish Dataset",
                    type="primary",
                ):

                    try:

                        config = st.session_state["config"] or {}

                        output_dir = Path(
                            config.get(
                                "output_dir",
                                "data/cleaned",
                            )
                        )

                        output_dir.mkdir(
                            parents=True,
                            exist_ok=True,
                        )

                        report = result.get("report", {})

                        report["human_approval"] = {
                            "approved": True,
                            "review_decisions": (
                                review_df.to_dict(orient="records")
                                if review_df is not None
                                else []
                            ),
                        }

                        # Save cleaned dataset and reports.
                        outputs = save_outputs(
                            cleaned_df,
                            report,
                            str(output_dir),
                            Path(
                                st.session_state["source_name"]
                            ).stem,
                        )

                        # Create permanent audit history record.
                        save_audit_record({
                            "dataset_name": st.session_state["source_name"],
                            "original_rows": len(raw_df),
                            "cleaned_rows": len(cleaned_df),
                            "original_columns": len(raw_df.columns),
                            "cleaned_columns": len(cleaned_df.columns),
                            "quality_score_before": before["quality_score"],
                            "quality_score_after": after["quality_score"],
                            "anomalies_detected": len(anomaly_list),
                            "validation_status": (
                                "Passed"
                                if validation.get("passed", False)
                                else "Failed"
                            ),
                            "human_approval_status": "Approved",
                            "reviewed_records": (
                                len(review_df)
                                if review_df is not None
                                else 0
                            ),
                            "approved_records": status_count(
                                review_df,
                                "Approved",
                            ),
                            "output_files": outputs,
                            "publication_status": "Published",
                        })

                        st.session_state["published"] = True
                        st.session_state["outputs"] = outputs

                        st.success(
                            "Dataset published and audit history "
                            "saved successfully!"
                        )

                    except Exception as error:

                        st.error(
                            f"Publication or audit error: {error}"
                        )

            # =================================================
            # 11. DOWNLOAD RESULTS
            # =================================================

            if st.session_state["published"]:

                st.header("11. Download Cleaned Dataset")

                csv_data = cleaned_df.to_csv(
                    index=False
                ).encode("utf-8")

                excel_buffer = BytesIO()

                cleaned_df.to_excel(
                    excel_buffer,
                    index=False,
                )

                dc1, dc2 = st.columns(2)

                dc1.download_button(
                    "⬇ Download Cleaned CSV",
                    data=csv_data,
                    file_name="cleaned_dataset.csv",
                    mime="text/csv",
                )

                dc2.download_button(
                    "⬇ Download Cleaned Excel",
                    data=excel_buffer.getvalue(),
                    file_name="cleaned_dataset.xlsx",
                    mime=(
                        "application/vnd.openxmlformats-officedocument."
                        "spreadsheetml.sheet"
                    ),
                )

                st.success(
                    "Your cleaned dataset is ready!"
                )

                with st.expander("View Publication Details"):
                    st.json(st.session_state["outputs"])

    except Exception as error:

        st.error(
            f"Application error: {error}"
        )

else:

    st.info(
        "Upload a CSV or Excel file to begin."
    )

    st.markdown(
        """
        ### How it works

        1. Upload your dataset.
        2. Profile the data.
        3. Run AI cleaning agents.
        4. Review data quality analytics.
        5. Inspect anomalies.
        6. Detect data drift.
        7. Investigate possible root causes.
        8. Validate the cleaned dataset.
        9. Prioritize data quality issues.
        10. Analyse individual columns.
        11. Review individual records.
        12. Generate AI correction recommendations.
        13. Approve publication.
        14. Download the cleaned dataset.
        """
    )

        # =========================================================
# 12. MONITORING DASHBOARD
# =========================================================

st.divider()

st.header("12. Monitoring Dashboard")

st.caption(
    "Monitor pipeline execution, agent activity, "
    "warnings, failures and dataset audit events."
)

log_df = load_monitoring_logs()

if log_df.empty:

    st.info(
        "No monitoring logs are available yet. "
        "Run the AI cleaning pipeline to generate logs."
    )

else:

    log_df["Event"] = log_df["Message"].apply(classify_log)

    # -----------------------------------------------------
    # MONITORING SUMMARY
    # -----------------------------------------------------

    st.subheader("Monitoring Overview")

    total_logs = len(log_df)

    successful_agents = int(
        log_df["Event"].eq("Agent Completed").sum()
    )

    failed_agents = int(
        log_df["Event"].eq("Agent Failed").sum()
    )

    pipeline_runs = int(
        log_df["Event"].isin(
            ["Pipeline Completed", "Pipeline Failed"]
        ).sum()
    )

    m1, m2, m3, m4 = st.columns(4)

    m1.metric("Total Log Events", total_logs)
    m2.metric("Completed Agents", successful_agents)
    m3.metric("Failed Agents", failed_agents)
    m4.metric("Pipeline Runs", pipeline_runs)

    st.divider()

    # -----------------------------------------------------
    # AGENT EXECUTION ACTIVITY
    # -----------------------------------------------------

    st.subheader("Agent Execution Activity")

    agent_logs = log_df[
        log_df["Event"].isin(
            [
                "Agent Started",
                "Agent Completed",
                "Agent Failed",
            ]
        )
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

    # -----------------------------------------------------
    # PIPELINE EXECUTION HISTORY
    # -----------------------------------------------------

    st.subheader("Pipeline Execution History")

    pipeline_logs = log_df[
        log_df["Event"].isin(
            [
                "Pipeline Started",
                "Pipeline Completed",
                "Pipeline Failed",
            ]
        )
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

    # -----------------------------------------------------
    # WARNINGS AND ERRORS
    # -----------------------------------------------------

    st.subheader("Warnings and Errors")

    problem_logs = log_df[
        log_df["Level"].isin(
            ["WARNING", "ERROR", "CRITICAL"]
        )
    ].copy()

    if problem_logs.empty:

        st.success(
            "No warnings or errors were recorded."
        )

    else:

        st.dataframe(
            problem_logs.iloc[::-1],
            use_container_width=True,
            hide_index=True,
        )

    st.divider()

    # -----------------------------------------------------
    # DATASET AUDIT HISTORY FROM MONITORING LOG
    # -----------------------------------------------------

    st.subheader("Dataset Audit History")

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

    # -----------------------------------------------------
    # COMPLETE MONITORING LOG
    # -----------------------------------------------------

    st.subheader("Recent Monitoring Log")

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

    log_limit = st.selectbox(
        "Number of recent entries to display",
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

    # -----------------------------------------------------
    # DOWNLOAD MONITORING LOGS
    # -----------------------------------------------------

    st.download_button(
        "⬇ Download Monitoring Logs",
        data=log_df.to_csv(
            index=False
        ).encode("utf-8"),
        file_name="monitoring_logs.csv",
        mime="text/csv",
    )

    st.divider()

    # -----------------------------------------------------
    # REFRESH DASHBOARD
    # -----------------------------------------------------

    if st.button("🔄 Refresh Monitoring Dashboard"):
        st.rerun()


# =========================================================
# 13. AUDIT HISTORY DASHBOARD
# =========================================================

st.divider()

st.header("13. Audit History Dashboard")

st.caption(
    "Review historical dataset cleaning runs, "
    "quality improvements, approvals and publications."
)

# ---------------------------------------------------------
# LOAD AUDIT HISTORY
# ---------------------------------------------------------

try:

    audit_df = load_audit_history()

except Exception as error:

    audit_df = pd.DataFrame()

    st.error(
        f"Unable to load audit history: {error}"
    )

if audit_df.empty:

    st.info(
        "No audit history records are available yet. "
        "Publish a cleaned dataset to create your first record."
    )

else:

    # -----------------------------------------------------
    # PREPARE AUDIT DATA
    # -----------------------------------------------------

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
        )

    # -----------------------------------------------------
    # AUDIT OVERVIEW
    # -----------------------------------------------------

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

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Total Audit Records",
        total_runs,
    )

    c2.metric(
        "Published Runs",
        int(published_runs),
    )

    c3.metric(
        "Failed Validations",
        int(failed_validations),
    )

    c4.metric(
        "Unique Datasets",
        unique_datasets,
    )

    st.divider()

    # -----------------------------------------------------
    # FILTER AUDIT HISTORY
    # -----------------------------------------------------

    st.subheader("Filter Audit Records")

    f1, f2 = st.columns(2)

    if "dataset_name" in audit_df.columns:

        dataset_options = [
            "All"
        ] + sorted(
            audit_df["dataset_name"]
            .dropna()
            .astype(str)
            .unique()
            .tolist()
        )

    else:
        dataset_options = ["All"]

    selected_dataset = f1.selectbox(
        "Filter by dataset",
        dataset_options,
        key="audit_dataset_filter",
    )

    if "publication_status" in audit_df.columns:

        status_options = [
            "All"
        ] + sorted(
            audit_df["publication_status"]
            .dropna()
            .astype(str)
            .unique()
            .tolist()
        )

    else:
        status_options = ["All"]

    selected_status = f2.selectbox(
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

    # -----------------------------------------------------
    # AUDIT HISTORY TABLE
    # -----------------------------------------------------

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

    # -----------------------------------------------------
    # QUALITY SCORE COMPARISON
    # -----------------------------------------------------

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

    # -----------------------------------------------------
    # SELECTED AUDIT RECORD DETAILS
    # -----------------------------------------------------

    st.subheader("Audit Record Details")

    if not filtered_audit.empty:

        record_options = list(
            range(len(filtered_audit))
        )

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

        st.json(
            selected_record.to_dict()
        )

    else:

        st.info(
            "No records match the selected filters."
        )

    st.divider()

    # -----------------------------------------------------
    # DOWNLOAD AUDIT HISTORY
    # -----------------------------------------------------

    st.subheader("Export Audit History")

    st.download_button(
        label="⬇ Download Filtered Audit History",
        data=filtered_audit.to_csv(
            index=False
        ).encode("utf-8"),
        file_name="audit_history.csv",
        mime="text/csv",
        key="download_audit_history",
    )

    st.download_button(
        label="⬇ Download Complete Audit History",
        data=audit_df.to_csv(
            index=False
        ).encode("utf-8"),
        file_name="complete_audit_history.csv",
        mime="text/csv",
        key="download_complete_audit_history",
    )

    st.divider()

    if st.button(
        "🔄 Refresh Audit History",
        key="refresh_audit_history",
    ):
        st.rerun()
    
