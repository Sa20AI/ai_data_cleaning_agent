
import pandas as pd
import streamlit as st

from src.approval import create_review_queue
from src.recommendation_agent import generate_recommendations

from src.feedback import (
    save_feedback,
    get_feedback_summary,
)

from src.feedback_learning_agent import analyze_feedback


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Review & Approval | AI Data Cleaning",
    page_icon="✅",
    layout="wide",
)


# =========================================================
# HELPER FUNCTIONS
# =========================================================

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


def safe_confidence(value):

    try:
        number = float(value)

        if pd.isna(number):
            return 0.0

        return max(0.0, min(1.0, number))

    except (TypeError, ValueError):
        return 0.0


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

    st.divider()

    st.markdown("### Review Tools")

    st.markdown(
        """
        - Record-Level Approval
        - AI Recommendations
        - Reviewer Feedback
        - Feedback Analytics
        - Feedback-Based Learning
        """
    )


# =========================================================
# PAGE HEADER
# =========================================================

st.title("✅ Review & Approval")

st.caption(
    "Review suspicious records, evaluate AI recommendations, "
    "make approval decisions, and improve future recommendations "
    "through user feedback."
)

st.divider()


# =========================================================
# LOAD SHARED PIPELINE DATA
# =========================================================

result = st.session_state.get("result")

source_name = st.session_state.get("source_name")

if not result:

    st.warning(
        "No cleaning pipeline results are available."
    )

    st.info(
        "Open Quick Clean, upload a dataset, "
        "and run the AI Cleaning Agents first."
    )

    st.page_link(
        "pages/1_Quick_Clean.py",
        label="Go to Quick Clean →",
        icon="🧹",
    )

    st.stop()


anomalies = result.get(
    "anomalies",
    {},
) or {}

if not isinstance(anomalies, dict):
    anomalies = {}

anomaly_list = anomalies.get(
    "anomalies",
    [],
) or []

profile = result.get(
    "profile",
    {},
) or {}


# =========================================================
# INITIALIZE REVIEW SESSION STATE
# =========================================================

if "review_df" not in st.session_state:
    st.session_state["review_df"] = None

if "recommendations" not in st.session_state:
    st.session_state["recommendations"] = None

if "review_page" not in st.session_state:
    st.session_state["review_page"] = 1

if "recommendation_page" not in st.session_state:
    st.session_state["recommendation_page"] = 1


# =========================================================
# REVIEW OVERVIEW
# =========================================================

st.subheader("Review Overview")

review_df = st.session_state.get("review_df")

if review_df is None:

    review_df = pd.DataFrame()

else:

    review_df = review_df.copy()


if review_df.empty:

    approved_count = 0
    pending_count = 0
    rejected_count = 0
    investigate_count = 0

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


review_metric1, review_metric2, review_metric3, review_metric4 = (
    st.columns(4)
)

review_metric1.metric(
    "Approved",
    approved_count,
)

review_metric2.metric(
    "Pending",
    pending_count,
)

review_metric3.metric(
    "Investigate",
    investigate_count,
)

review_metric4.metric(
    "Rejected",
    rejected_count,
)


st.divider()


# =========================================================
# 1. RECORD-LEVEL HUMAN APPROVAL
# =========================================================

st.header("1. Record-Level Human Approval")

st.caption(
    "Inspect flagged records and manually approve, reject, "
    "or investigate each record."
)


if st.session_state["review_df"] is None:

    try:

        st.session_state["review_df"] = create_review_queue(
            anomalies
        )

    except Exception as error:

        st.error(
            f"Unable to create the review queue: {error}"
        )

        st.stop()


review_df = st.session_state["review_df"]


if review_df is None or review_df.empty:

    st.success(
        "No records currently require manual review."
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

    st.write(
        f"**{len(review_df)} records** are available "
        "in the review queue."
    )

    review_filter = st.selectbox(
        "Filter records by decision",
        [
            "All",
            "Pending",
            "Approved",
            "Rejected",
            "Investigate",
        ],
        key="approval_review_filter",
    )

    if review_filter == "All":

        filtered_reviews = review_df.copy()

    else:

        filtered_reviews = review_df[
            review_df["decision"].astype(str) == review_filter
        ].copy()


    st.caption(
        f"Showing {len(filtered_reviews)} matching records."
    )


    if filtered_reviews.empty:

        st.info(
            "No records match the selected decision filter."
        )

    else:

        for idx, record in filtered_reviews.iterrows():

            row_value = record.get(
                "row",
                idx,
            )

            reason = record.get(
                "reason",
                "Unspecified issue",
            )

            severity = record.get(
                "severity",
                "Unknown",
            )

            with st.expander(
                f"Row {row_value} | {reason} | {severity}"
            ):

                st.write(
                    "**Column:**",
                    record.get("column", "Unknown"),
                )

                st.write(
                    "**Detected Value:**",
                    record.get("value", "Not available"),
                )

                st.write(
                    "**Reason:**",
                    reason,
                )

                st.write(
                    "**Severity:**",
                    severity,
                )

                decision_options = [
                    "Pending",
                    "Approved",
                    "Rejected",
                    "Investigate",
                ]

                current_decision = record.get(
                    "decision",
                    "Pending",
                )

                if current_decision not in decision_options:
                    current_decision = "Pending"

                decision = st.selectbox(
                    "Review Decision",
                    decision_options,
                    index=decision_options.index(
                        current_decision
                    ),
                    key=f"approval_decision_{idx}",
                )

                comment = st.text_input(
                    "Reviewer Comment",
                    value=str(
                        record.get(
                            "reviewer_comment",
                            "",
                        ) or ""
                    ),
                    key=f"approval_comment_{idx}",
                )

                if st.button(
                    "Save Review Decision",
                    key=f"approval_save_{idx}",
                ):

                    updated_reviews = (
                        st.session_state["review_df"].copy()
                    )

                    updated_reviews.loc[
                        idx,
                        "decision",
                    ] = decision

                    updated_reviews.loc[
                        idx,
                        "reviewer_comment",
                    ] = comment

                    st.session_state["review_df"] = (
                        updated_reviews
                    )

                    st.success(
                        "Review decision saved successfully."
                    )

                    st.rerun()


    st.divider()

    st.subheader("Review Summary")

    summary_df = (
        review_df["decision"]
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
        data=review_df.to_csv(
            index=False
        ).encode("utf-8"),
        file_name="review_decisions.csv",
        mime="text/csv",
        key="download_review_decisions",
    )


st.divider()


# =========================================================
# 2. AI CORRECTION RECOMMENDATIONS
# =========================================================

st.header("2. 🧠 AI Correction Recommendations")

st.caption(
    "Generate and review suggested corrections based on "
    "detected data quality issues."
)


if st.button(
    "Generate AI Recommendations",
    type="primary",
    key="generate_review_recommendations",
):

    try:

        with st.spinner(
            "AI is analyzing detected issues..."
        ):

            recommendations = generate_recommendations(
                anomalies,
                profile,
            )

        st.session_state["recommendations"] = recommendations

        st.session_state["recommendation_page"] = 1

        st.success(
            "AI recommendations generated successfully."
        )

        st.rerun()

    except Exception as error:

        st.error(
            f"Recommendation generation failed: {error}"
        )


recommendations = st.session_state.get(
    "recommendations"
)


if recommendations is None:

    st.info(
        "Click Generate AI Recommendations to begin."
    )

elif not recommendations:

    st.success(
        "No correction recommendations were generated."
    )

else:

    rec_df = pd.DataFrame(
        recommendations
    )

    if "confidence" not in rec_df.columns:

        st.error(
            "Recommendation results do not contain a confidence field."
        )

    else:

        rec_df["confidence"] = pd.to_numeric(
            rec_df["confidence"],
            errors="coerce",
        ).fillna(0).clip(0, 1)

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
            f"{len(rec_df)} recommendations generated."
        )

        rec1, rec2, rec3, rec4 = st.columns(4)

        rec1.metric(
            "Total Recommendations",
            len(rec_df),
        )

        rec2.metric(
            "High Confidence",
            high_count,
        )

        rec3.metric(
            "Medium Confidence",
            medium_count,
        )

        rec4.metric(
            "Low Confidence",
            low_count,
        )


        recommendation_filter = st.selectbox(
            "Filter recommendations",
            [
                "All",
                "High Confidence",
                "Medium Confidence",
                "Low Confidence",
            ],
            key="approval_recommendation_filter",
        )

        if recommendation_filter == "High Confidence":

            filtered_recommendations = rec_df[
                rec_df["confidence"] >= 0.75
            ].copy()

        elif recommendation_filter == "Medium Confidence":

            filtered_recommendations = rec_df[
                (
                    rec_df["confidence"] >= 0.40
                )
                & (
                    rec_df["confidence"] < 0.75
                )
            ].copy()

        elif recommendation_filter == "Low Confidence":

            filtered_recommendations = rec_df[
                rec_df["confidence"] < 0.40
            ].copy()

        else:

            filtered_recommendations = rec_df.copy()


        st.caption(
            f"{len(filtered_recommendations)} recommendations "
            "match this filter."
        )


        for index, recommendation in filtered_recommendations.iterrows():

            confidence = safe_confidence(
                recommendation.get("confidence", 0)
            )

            if confidence >= 0.75:
                confidence_label = "High Confidence"

            elif confidence >= 0.40:
                confidence_label = "Medium Confidence"

            else:
                confidence_label = "Low Confidence"


            with st.expander(
                f"Recommendation {index + 1} | {confidence_label}"
            ):

                st.write(
                    "**Column:**",
                    recommendation.get(
                        "column",
                        "Not specified",
                    ),
                )

                st.write(
                    "**Issue:**",
                    recommendation.get(
                        "issue",
                        "Not specified",
                    ),
                )

                st.write(
                    "**Recommended Action:**",
                    recommendation.get(
                        "recommended_action",
                        "Not specified",
                    ),
                )

                st.write(
                    "**Suggested Value:**",
                    recommendation.get(
                        "suggested_value",
                        "Not specified",
                    ),
                )

                st.write(
                    "**Explanation:**",
                    recommendation.get(
                        "explanation",
                        "No explanation available.",
                    ),
                )

                st.metric(
                    "AI Confidence",
                    f"{confidence * 100:.0f}%",
                )

                st.warning(
                    "Human approval is required before applying "
                    "any correction."
                )

                st.divider()

                st.markdown("**Rate This Recommendation**")

                feedback_key = (
                    f"review_feedback_{index}"
                )

                feedback_choice = st.radio(
                    "Was this recommendation helpful?",
                    [
                        "Helpful",
                        "Not Helpful",
                    ],
                    horizontal=True,
                    key=f"{feedback_key}_choice",
                )

                feedback_comments = st.text_area(
                    "Feedback Comments (Optional)",
                    key=f"{feedback_key}_comments",
                    placeholder=(
                        "Explain why this recommendation "
                        "was helpful or not helpful."
                    ),
                )

                if st.button(
                    "Submit Feedback",
                    key=f"{feedback_key}_submit",
                ):

                    try:

                        save_feedback(
                            dataset_name=(
                                source_name or "Unknown Dataset"
                            ),
                            column_name=str(
                                recommendation.get(
                                    "column",
                                    "Not specified",
                                )
                            ),
                            recommendation=str(
                                recommendation.get(
                                    "recommended_action",
                                    "",
                                )
                            ),
                            helpful=(
                                feedback_choice == "Helpful"
                            ),
                            comments=feedback_comments,
                        )

                        st.success(
                            "Your feedback has been saved successfully."
                        )

                    except Exception as error:

                        st.error(
                            f"Unable to save feedback: {error}"
                        )


    st.download_button(
        "⬇ Download AI Recommendations",
        data=rec_df.to_csv(
            index=False
        ).encode("utf-8"),
        file_name="ai_correction_recommendations.csv",
        mime="text/csv",
        key="download_ai_correction_recommendations",
    )


st.divider()


# =========================================================
# 3. RECOMMENDATION FEEDBACK ANALYTICS
# =========================================================

st.header("3. 📊 Recommendation Feedback Analytics")

st.caption(
    "Monitor how users rate AI-generated recommendations."
)


try:

    feedback_summary = get_feedback_summary()

    feedback_col1, feedback_col2, feedback_col3 = (
        st.columns(3)
    )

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

    st.error(
        f"Unable to load feedback analytics: {error}"
    )


st.divider()


# =========================================================
# 4. FEEDBACK-BASED LEARNING
# =========================================================

st.header("4. 📈 Feedback-Based Learning")

st.caption(
    "Analyze feedback patterns to identify which AI "
    "recommendations work well and which need improvement."
)


try:

    learning_result = analyze_feedback()

    if learning_result.get("status") == "No Feedback Available":

        st.info(
            "No feedback is available for learning analysis yet. "
            "Submit feedback on AI recommendations first."
        )

    else:

        st.subheader("Learning Analysis Overview")

        lc1, lc2, lc3, lc4 = st.columns(4)

        lc1.metric(
            "Total Feedback",
            learning_result.get("total_feedback", 0),
        )

        lc2.metric(
            "Helpful",
            learning_result.get("helpful_count", 0),
        )

        lc3.metric(
            "Not Helpful",
            learning_result.get("not_helpful_count", 0),
        )

        lc4.metric(
            "Helpful Percentage",
            f"{learning_result.get('helpful_percentage', 0)}%",
        )


        st.divider()

        # ---------------------------------------------
        # RECOMMENDATION PATTERNS
        # ---------------------------------------------

        st.subheader("Recommendation Pattern Analysis")

        patterns = learning_result.get(
            "patterns",
            [],
        )

        if patterns:

            patterns_df = pd.DataFrame(patterns)

            st.dataframe(
                patterns_df,
                use_container_width=True,
                hide_index=True,
            )

            st.download_button(
                "⬇ Download Recommendation Pattern Report",
                data=patterns_df.to_csv(
                    index=False
                ).encode("utf-8"),
                file_name="feedback_pattern_analysis.csv",
                mime="text/csv",
                key="download_review_feedback_patterns",
            )

            needs_improvement = [
                item
                for item in patterns
                if item.get("finding") == "Needs Improvement"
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
                "More feedback is needed to identify "
                "repeated recommendation patterns."
            )


        st.divider()

        # ---------------------------------------------
        # COLUMN-LEVEL FEEDBACK INSIGHTS
        # ---------------------------------------------

        st.subheader("Column-Level Feedback Insights")

        column_insights = learning_result.get(
            "column_insights",
            [],
        )

        if column_insights:

            column_df = pd.DataFrame(
                column_insights
            )

            st.dataframe(
                column_df,
                use_container_width=True,
                hide_index=True,
            )

            st.download_button(
                "⬇ Download Column Feedback Report",
                data=column_df.to_csv(
                    index=False
                ).encode("utf-8"),
                file_name="column_feedback_analysis.csv",
                mime="text/csv",
                key="download_review_column_feedback",
            )

        else:

            st.info(
                "No column-level feedback insights are available."
            )


        st.divider()

        # ---------------------------------------------
        # LEARNING INSIGHTS
        # ---------------------------------------------

        st.subheader("Learning Insights")

        for insight in learning_result.get(
            "learning_insights",
            [],
        ):

            st.info(insight)

        st.caption(
            "This analysis identifies feedback patterns and "
            "improvement opportunities. It does not automatically "
            "retrain or modify the AI model."
        )


except Exception as error:

    st.error(
        f"Feedback learning analysis failed: {error}"
    )


# =========================================================
# REFRESH ANALYTICS
# =========================================================

st.divider()

if st.button(
    "🔄 Refresh Review & Feedback Analytics",
    key="refresh_review_analytics",
):

    st.rerun()


# =========================================================
# FOOTER
# =========================================================

st.divider()

st.caption(
    "AI Data Cleaning Platform | Review & Approval | "
    "Human-in-the-Loop AI"
)
