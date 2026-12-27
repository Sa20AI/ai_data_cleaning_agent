import pandas as pd
import streamlit as st

from src.connectors import load_audit_history
from src.monitoring import LOG_FILE


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="AI Data Cleaning Platform",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =========================================================
# CUSTOM STYLING
# =========================================================

st.markdown(
    """
    <style>
    .main-title {
        font-size: 34px;
        font-weight: 700;
        margin-bottom: 4px;
    }

    .subtitle {
        color: #8A8F98;
        font-size: 15px;
        margin-bottom: 25px;
    }

    .section-title {
        font-size: 21px;
        font-weight: 650;
        margin-top: 15px;
        margin-bottom: 12px;
    }

    .feature-card {
        padding: 18px;
        border: 1px solid rgba(128, 128, 128, 0.25);
        border-radius: 12px;
        min-height: 145px;
    }

    .feature-icon {
        font-size: 27px;
        margin-bottom: 8px;
    }

    .feature-name {
        font-size: 17px;
        font-weight: 650;
        margin-bottom: 6px;
    }

    .feature-description {
        font-size: 13px;
        color: #8A8F98;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# HELPER FUNCTIONS
# =========================================================

def load_audit_data():
    try:
        dataframe = load_audit_history()

        if dataframe is None:
            return pd.DataFrame()

        return dataframe.copy()

    except Exception as error:
        st.warning(f"Unable to load audit history: {error}")
        return pd.DataFrame()


def load_recent_activity(limit=8):
    columns = ["Timestamp", "Level", "Message"]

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
                        "Message": parts[3],
                    })

    except Exception as error:
        st.warning(f"Unable to read activity logs: {error}")
        return pd.DataFrame(columns=columns)

    activity_df = pd.DataFrame(records, columns=columns)

    return activity_df.tail(limit).iloc[::-1].reset_index(drop=True)


def get_status_count(dataframe, column, expected_value):
    if column not in dataframe.columns:
        return 0

    return int(
        dataframe[column]
        .astype(str)
        .str.lower()
        .eq(expected_value.lower())
        .sum()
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

    st.page_link(
        "pages/4_Review_Approval.py",
        label="Review & Approval",
        icon="✅",
    )

    st.page_link(
        "pages/5_Monitoring.py",
        label="Monitoring",
        icon="📡",
    )

    st.page_link(
        "pages/6_Audit_History.py",
        label="Audit History",
        icon="📚",
    )

    st.divider()

    st.markdown("### Platform Features")

    st.markdown(
        """
        - Data Profiling
        - AI-Powered Cleaning
        - Data Quality Analytics
        - Anomaly Detection
        - Drift Detection
        - AI Recommendations
        - Root Cause Analysis
        - Human Review and Approval
        - Feedback Learning
        - Pipeline Monitoring
        - Audit History
        """
    )

    st.divider()

    if st.button("🔄 Refresh Dashboard", use_container_width=True):
        st.rerun()


# =========================================================
# HEADER
# =========================================================

st.markdown(
    '<div class="main-title">🤖 AI Data Cleaning Platform</div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="subtitle">'
    'Intelligent data cleaning, quality monitoring, '
    'and AI-powered insights in one place.'
    '</div>',
    unsafe_allow_html=True,
)

st.divider()


# =========================================================
# LOAD DATA
# =========================================================

audit_df = load_audit_data()
activity_df = load_recent_activity()


# =========================================================
# KEY PERFORMANCE INDICATORS
# =========================================================

st.markdown(
    '<div class="section-title">Platform Overview</div>',
    unsafe_allow_html=True,
)

if audit_df.empty:
    total_runs = 0
    published_runs = 0
    failed_validations = 0
    unique_datasets = 0

else:
    total_runs = len(audit_df)

    published_runs = get_status_count(
        audit_df,
        "publication_status",
        "published",
    )

    failed_validations = get_status_count(
        audit_df,
        "validation_status",
        "failed",
    )

    if "dataset_name" in audit_df.columns:
        unique_datasets = audit_df["dataset_name"].nunique()
    else:
        unique_datasets = 0


metric1, metric2, metric3, metric4 = st.columns(4)

with metric1:
    st.metric(
        "Total Cleaning Runs",
        total_runs,
    )

with metric2:
    st.metric(
        "Published Datasets",
        published_runs,
    )

with metric3:
    st.metric(
        "Failed Validations",
        failed_validations,
    )

with metric4:
    st.metric(
        "Unique Datasets",
        unique_datasets,
    )


st.divider()


# =========================================================
# QUICK ACTION
# =========================================================

st.markdown(
    '<div class="section-title">Get Started</div>',
    unsafe_allow_html=True,
)

left, right = st.columns([2, 1])

with left:
    st.markdown(
        """
        ### 🧹 Start a New Cleaning Workflow

        Upload your dataset, inspect data quality, run the
        multi-agent cleaning pipeline, review AI recommendations,
        and validate the cleaned output.
        """
    )

    if st.button(
        "Open Quick Clean →",
        type="primary",
        use_container_width=True,
    ):
        st.switch_page("pages/1_Quick_Clean.py")

with right:
    st.info(
        """
        **Your platform includes**

        - Automated data profiling
        - Multi-agent AI cleaning
        - Quality improvement analysis
        - Drift and anomaly detection
        - Human approval workflows
        """
    )


st.divider()


# =========================================================
# FEATURE OVERVIEW
# =========================================================

st.markdown(
    '<div class="section-title">Platform Capabilities</div>',
    unsafe_allow_html=True,
)

feature_columns = st.columns(3)

features = [
    (
        "📊",
        "Data Quality",
        "Analyze missing values, data quality scores, "
        "and cleaning improvements.",
    ),
    (
        "🧠",
        "AI Insights",
        "Explore drift detection, recommendations, "
        "and root cause analysis.",
    ),
    (
        "🔍",
        "Anomaly Detection",
        "Identify unusual patterns and potential "
        "data quality problems.",
    ),
    (
        "✅",
        "Review & Approval",
        "Review AI recommendations and manage "
        "human approval decisions.",
    ),
    (
        "📈",
        "Feedback Learning",
        "Analyze user feedback and identify "
        "recommendation improvement patterns.",
    ),
    (
        "⚙️",
        "Monitoring & Audit",
        "Track pipeline activity, execution logs, "
        "and historical cleaning records.",
    ),
]

for index, feature in enumerate(features):
    column = feature_columns[index % 3]

    with column:
        st.markdown(
            f"""
            <div class="feature-card">
                <div class="feature-icon">{feature[0]}</div>
                <div class="feature-name">{feature[1]}</div>
                <div class="feature-description">
                    {feature[2]}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if index % 3 == 2:
        st.write("")


st.divider()


# =========================================================
# QUALITY IMPROVEMENT HISTORY
# =========================================================

st.markdown(
    '<div class="section-title">Data Quality Improvement</div>',
    unsafe_allow_html=True,
)

required_columns = [
    "quality_score_before",
    "quality_score_after",
]

if (
    not audit_df.empty
    and all(column in audit_df.columns for column in required_columns)
):
    quality_df = audit_df[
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

    quality_df = quality_df.dropna()

    if not quality_df.empty:
        quality_df["Quality Improvement"] = (
            quality_df["quality_score_after"]
            - quality_df["quality_score_before"]
        )

        average_improvement = quality_df[
            "Quality Improvement"
        ].mean()

        c1, c2 = st.columns(2)

        c1.metric(
            "Average Quality Improvement",
            f"{average_improvement:+.2f}",
        )

        c2.metric(
            "Runs with Quality Data",
            len(quality_df),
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
            "Quality score history will appear after "
            "cleaning runs have been published."
        )

else:
    st.info(
        "No quality improvement history is available yet. "
        "Run and publish a cleaning workflow to populate this section."
    )


st.divider()


# =========================================================
# RECENT CLEANING HISTORY
# =========================================================

st.markdown(
    '<div class="section-title">Recent Cleaning Runs</div>',
    unsafe_allow_html=True,
)

if audit_df.empty:
    st.info(
        "No cleaning runs are available yet. "
        "Start your first workflow using Quick Clean."
    )

else:
    recent_df = audit_df.copy()

    if "audit_timestamp" in recent_df.columns:
        recent_df["audit_timestamp"] = pd.to_datetime(
            recent_df["audit_timestamp"],
            errors="coerce",
            utc=True,
        )

        recent_df = recent_df.sort_values(
            "audit_timestamp",
            ascending=False,
        )

    display_columns = [
        column
        for column in [
            "audit_timestamp",
            "dataset_name",
            "original_rows",
            "cleaned_rows",
            "quality_score_before",
            "quality_score_after",
            "validation_status",
            "publication_status",
        ]
        if column in recent_df.columns
    ]

    if display_columns:
        st.dataframe(
            recent_df[display_columns].head(8),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info(
            "Audit records exist, but no recognized display columns "
            "were found."
        )


st.divider()


# =========================================================
# RECENT PLATFORM ACTIVITY
# =========================================================

st.markdown(
    '<div class="section-title">Recent Platform Activity</div>',
    unsafe_allow_html=True,
)

if activity_df.empty:
    st.info(
        "No platform activity logs are available yet."
    )

else:
    st.dataframe(
        activity_df,
        use_container_width=True,
        hide_index=True,
    )


# =========================================================
# FOOTER
# =========================================================

st.divider()

st.caption(
    "AI Data Cleaning Platform | "
    "Multi-Agent Data Quality System | "
    "Python + LangGraph + Streamlit"
)