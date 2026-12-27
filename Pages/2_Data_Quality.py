
import pandas as pd
import streamlit as st

from src.quality_metrics import (
    calculate_quality_metrics,
    missing_value_report,
)

from src.quality_comparison import (
    compare_quality,
    comparison_table,
)


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Data Quality | AI Data Cleaning",
    page_icon="📊",
    layout="wide",
)


# =========================================================
# HELPER FUNCTIONS
# =========================================================

def safe_number(value):
    """Convert a value to a number, or return None if unavailable."""

    if value is None:
        return None

    try:
        number = pd.to_numeric(value, errors="coerce")

        if pd.isna(number):
            return None

        return float(number)

    except (TypeError, ValueError):
        return None


def display_percentage(value):
    """Format a quality metric safely."""

    number = safe_number(value)

    if number is None:
        return "N/A"

    return f"{number:.2f}%"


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

    st.divider()

    st.markdown("### Data Quality Tools")

    st.markdown(
        """
        - Quality Score
        - Completeness
        - Uniqueness
        - Validity
        - Consistency
        - Missing Value Analysis
        - Before vs After Comparison
        - Cleaning Impact Analysis
        """
    )


# =========================================================
# PAGE HEADER
# =========================================================

st.title("📊 Data Quality Analytics")

st.caption(
    "Measure, compare, and understand the quality "
    "of your original and cleaned datasets."
)

st.divider()


# =========================================================
# LOAD SHARED DATA
# =========================================================

raw_df = st.session_state.get("raw_df")
cleaned_df = st.session_state.get("cleaned_df")
config = st.session_state.get("config") or {}


# =========================================================
# CHECK DATA AVAILABILITY
# =========================================================

if raw_df is None:

    st.warning(
        "No original dataset is available yet."
    )

    st.info(
        "Please open Quick Clean, upload a dataset, "
        "and run the cleaning workflow first."
    )

    st.page_link(
        "pages/1_Quick_Clean.py",
        label="Go to Quick Clean →",
        icon="🧹",
    )

    st.stop()


if cleaned_df is None:

    st.info(
        "Your original dataset is available, but the AI cleaning "
        "workflow has not completed yet."
    )

    st.page_link(
        "pages/1_Quick_Clean.py",
        label="Run AI Cleaning →",
        icon="🚀",
    )

    st.stop()


# =========================================================
# QUALITY RULES
# =========================================================

quality_rules = (
    config.get("cleaning", {})
    .get("quality_rules", {})
)


# =========================================================
# CALCULATE QUALITY METRICS
# =========================================================

try:

    before = calculate_quality_metrics(
        raw_df,
        quality_rules,
    )

    after = calculate_quality_metrics(
        cleaned_df,
        quality_rules,
    )

except Exception as error:

    st.error(
        f"Unable to calculate quality metrics: {error}"
    )

    st.stop()


# =========================================================
# OVERALL QUALITY SCORE
# =========================================================

st.subheader("Overall Data Quality")

score_before = safe_number(
    before.get("quality_score")
)

score_after = safe_number(
    after.get("quality_score")
)

if score_before is not None and score_after is not None:

    improvement = score_after - score_before

else:

    improvement = None


col1, col2, col3 = st.columns(3)

col1.metric(
    "Before Cleaning",
    display_percentage(score_before),
)

col2.metric(
    "After Cleaning",
    display_percentage(score_after),
    delta=(
        f"{improvement:+.2f}%"
        if improvement is not None
        else None
    ),
)

col3.metric(
    "Quality Improvement",
    (
        f"{improvement:+.2f} points"
        if improvement is not None
        else "N/A"
    ),
    help=(
        "Difference between quality scores before "
        "and after cleaning."
    ),
)

st.divider()


# =========================================================
# QUALITY DIMENSION ANALYSIS
# =========================================================

st.subheader("Quality Dimension Analysis")

metric_columns = st.columns(4)

quality_dimensions = [
    ("Completeness", "completeness"),
    ("Uniqueness", "uniqueness"),
    ("Validity", "validity"),
    ("Consistency", "consistency"),
]

for index, (label, key) in enumerate(quality_dimensions):

    before_value = safe_number(
        before.get(key)
    )

    after_value = safe_number(
        after.get(key)
    )

    if before_value is None or after_value is None:

        metric_columns[index].metric(
            label,
            display_percentage(after_value),
            delta=None,
        )

    else:

        difference = after_value - before_value

        metric_columns[index].metric(
            label,
            f"{after_value:.2f}%",
            delta=f"{difference:+.2f}%",
        )


st.divider()


# =========================================================
# BEFORE VS AFTER COMPARISON
# =========================================================

st.subheader("Before vs After Cleaning")

comparison_data = {}

for label, key in quality_dimensions:

    comparison_data[label] = {
        "Before Cleaning": safe_number(
            before.get(key)
        ),
        "After Cleaning": safe_number(
            after.get(key)
        ),
    }


comparison = pd.DataFrame.from_dict(
    comparison_data,
    orient="index",
)

st.bar_chart(comparison)

with st.expander("View Detailed Quality Comparison"):

    st.dataframe(
        comparison,
        use_container_width=True,
    )


st.divider()


# =========================================================
# QUALITY COMPARISON AGENT
# =========================================================

st.subheader("🧠 Data Quality Comparison Agent")

try:

    comparison_result = compare_quality(
        raw_df,
        cleaned_df,
        quality_rules,
    )

    improvement_value = safe_number(
        comparison_result.get("overall_improvement")
    )

    st.metric(
        "Overall Quality Improvement",
        (
            f"{improvement_value:+.2f} percentage points"
            if improvement_value is not None
            else "N/A"
        ),
    )

    st.info(
        comparison_result.get(
            "summary",
            "Quality comparison completed.",
        )
    )

    comparison_df = comparison_table(
        comparison_result
    )

    st.markdown("#### Detailed Comparison")

    st.dataframe(
        comparison_df,
        use_container_width=True,
        hide_index=True,
    )

    # -----------------------------------------------------
    # CLEANING IMPACT ANALYSIS
    # -----------------------------------------------------

    with st.expander("View Cleaning Impact Analysis"):

        removed_columns = comparison_result.get(
            "removed_columns",
            [],
        )

        added_columns = comparison_result.get(
            "added_columns",
            [],
        )

        removed_rows = comparison_result.get(
            "removed_rows",
            0,
        )

        introduced_missing = comparison_result.get(
            "introduced_missing_values",
            0,
        )

        # Lists are counted here because Streamlit metrics
        # require numeric values.

        removed_column_count = len(
            removed_columns
        )

        added_column_count = len(
            added_columns
        )

        impact1, impact2 = st.columns(2)

        impact1.metric(
            "Rows Removed",
            removed_rows,
        )

        impact2.metric(
            "Columns Removed",
            removed_column_count,
        )

        impact3, impact4 = st.columns(2)

        impact3.metric(
            "Columns Added",
            added_column_count,
        )

        impact4.metric(
            "Additional Missing Values",
            introduced_missing,
        )

        # Show actual column names separately.

        if removed_columns:

            st.markdown("#### Removed Columns")

            st.write(removed_columns)

        if added_columns:

            st.markdown("#### Added Columns")

            st.write(added_columns)

        # -------------------------------------------------
        # QUALITY REGRESSIONS
        # -------------------------------------------------

        regressions = comparison_result.get(
            "regressions",
            [],
        )

        if regressions:

            st.warning(
                "Some measured quality dimensions declined."
            )

            st.dataframe(
                pd.DataFrame(regressions),
                use_container_width=True,
                hide_index=True,
            )

        else:

            st.success(
                "No measured quality dimension declined."
            )

except Exception as error:

    st.error(
        f"Quality comparison could not be completed: {error}"
    )


st.divider()


# =========================================================
# MISSING VALUE ANALYSIS
# =========================================================

st.subheader("Missing Value Analysis")

try:

    missing_report = missing_value_report(
        raw_df
    )

    if missing_report.empty:

        st.success(
            "No missing values were found in the original dataset."
        )

    else:

        st.dataframe(
            missing_report,
            use_container_width=True,
            hide_index=True,
        )

        if (
            "Column" in missing_report.columns
            and "Missing Percentage" in missing_report.columns
        ):

            st.markdown("#### Missing Values by Column")

            missing_chart = missing_report.set_index(
                "Column"
            )["Missing Percentage"]

            st.bar_chart(
                missing_chart
            )

except Exception as error:

    st.error(
        f"Missing value analysis failed: {error}"
    )


st.divider()


# =========================================================
# DATASET SIZE COMPARISON
# =========================================================

st.subheader("Dataset Overview")

overview1, overview2, overview3, overview4 = st.columns(4)

overview1.metric(
    "Original Rows",
    len(raw_df),
)

overview2.metric(
    "Cleaned Rows",
    len(cleaned_df),
)

overview3.metric(
    "Original Columns",
    len(raw_df.columns),
)

overview4.metric(
    "Cleaned Columns",
    len(cleaned_df.columns),
)


st.divider()


# =========================================================
# DATASET PREVIEWS
# =========================================================

st.subheader("Dataset Preview")

original_tab, cleaned_tab = st.tabs(
    [
        "Original Dataset",
        "Cleaned Dataset",
    ]
)

with original_tab:

    st.dataframe(
        raw_df.head(100),
        use_container_width=True,
        hide_index=True,
    )

with cleaned_tab:

    st.dataframe(
        cleaned_df.head(100),
        use_container_width=True,
        hide_index=True,
    )


st.divider()


# =========================================================
# DOWNLOAD QUALITY REPORT
# =========================================================

st.subheader("Export Quality Report")

report_data = pd.DataFrame(
    {
        "Metric": [
            "Quality Score",
            "Completeness",
            "Uniqueness",
            "Validity",
            "Consistency",
        ],
        "Before Cleaning": [
            safe_number(before.get("quality_score")),
            safe_number(before.get("completeness")),
            safe_number(before.get("uniqueness")),
            safe_number(before.get("validity")),
            safe_number(before.get("consistency")),
        ],
        "After Cleaning": [
            safe_number(after.get("quality_score")),
            safe_number(after.get("completeness")),
            safe_number(after.get("uniqueness")),
            safe_number(after.get("validity")),
            safe_number(after.get("consistency")),
        ],
    }
)

st.download_button(
    label="⬇ Download Quality Report",
    data=report_data.to_csv(
        index=False
    ).encode("utf-8"),
    file_name="data_quality_report.csv",
    mime="text/csv",
    use_container_width=True,
)


# =========================================================
# FOOTER
# =========================================================

st.divider()

st.caption(
    "AI Data Cleaning Platform | Data Quality Analytics"
)
