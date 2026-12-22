
import os
import json
from pathlib import Path
from io import BytesIO

import pandas as pd
import streamlit as st

from dotenv import load_dotenv

from src.agent import run_pipeline
from src.connectors import save_outputs

from src.quality_metrics import (
    calculate_quality_metrics,
    missing_value_report
)

from src.approval import create_review_queue

from src.recommendation_agent import (
    generate_recommendations
)


# ==========================================
# INITIAL CONFIGURATION
# ==========================================

load_dotenv()

st.set_page_config(
    page_title="AI Data Cleaning Platform",
    page_icon="🤖",
    layout="wide"
)


# ==========================================
# SESSION STATE INITIALIZATION
# ==========================================

defaults = {
    "result": None,
    "review_df": None,
    "recommendations": None,
    "published": False,
    "outputs": None,
    "source_name": None
}

for key, value in defaults.items():

    if key not in st.session_state:
        st.session_state[key] = value


# ==========================================
# HEADER
# ==========================================

st.title("🤖 AI Data Cleaning Platform")

st.caption(
    "Multi-Agent AI Data Quality System | "
    "Python + LangGraph + OpenAI + Streamlit"
)

st.divider()


# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.title("⚙️ Settings")

llm_enabled = st.sidebar.toggle(
    "Enable AI Intelligence",
    value=True
)

st.sidebar.markdown("---")

st.sidebar.info(
    """
    Available features:

    - Data profiling
    - AI-powered cleaning
    - Data validation
    - Anomaly detection
    - Human approval
    - AI recommendations
    - Data quality analytics
    """
)

if st.sidebar.button("Reset Application"):

    for key in defaults:
        st.session_state[key] = defaults[key]

    st.rerun()


# ==========================================
# DATA UPLOAD
# ==========================================

st.header("1. Upload Dataset")

uploaded_file = st.file_uploader(
    "Choose CSV or Excel file",
    type=["csv", "xlsx", "xls"]
)

if uploaded_file is not None:

    try:

        if uploaded_file.name.lower().endswith(".csv"):

            raw_df = pd.read_csv(uploaded_file)

        else:

            raw_df = pd.read_excel(uploaded_file)

        current_source = uploaded_file.name

        # Reset old results when a different file is uploaded.
        if st.session_state["source_name"] != current_source:

            st.session_state["result"] = None
            st.session_state["review_df"] = None
            st.session_state["recommendations"] = None
            st.session_state["published"] = False
            st.session_state["outputs"] = None

            st.session_state["source_name"] = current_source

        st.success("Dataset uploaded successfully!")

        st.subheader("Original Dataset")

        st.dataframe(
            raw_df.head(50),
            use_container_width=True
        )

        st.write("Dataset shape:", raw_df.shape)

        # ==========================================
        # DATA PROFILING
        # ==========================================

        st.header("2. Data Profiling")

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Total Rows",
            len(raw_df)
        )

        c2.metric(
            "Total Columns",
            len(raw_df.columns)
        )

        c3.metric(
            "Missing Values",
            int(raw_df.isna().sum().sum())
        )

        c4.metric(
            "Duplicate Rows",
            int(raw_df.duplicated().sum())
        )

        with st.expander("View detailed column profile"):

            profile_table = pd.DataFrame({
                "Column": raw_df.columns,
                "Data Type": raw_df.dtypes.astype(str).values,
                "Missing Values": raw_df.isna().sum().values,
                "Unique Values": raw_df.nunique().values
            })

            st.dataframe(
                profile_table,
                use_container_width=True
            )

        # ==========================================
        # RUN AI AGENTS
        # ==========================================

        st.header("3. AI Data Cleaning")

        if st.button(
            "🚀 Run AI Cleaning Agents",
            type="primary"
        ):

            try:

                config_path = Path("config.json")

                if not config_path.exists():

                    st.error("config.json not found!")

                    st.stop()

                config = json.loads(
                    config_path.read_text(
                        encoding="utf-8"
                    )
                )

                config["llm_enabled"] = (
                    llm_enabled
                    and bool(os.getenv("OPENAI_API_KEY"))
                )

                with st.spinner(
                    "Running LangGraph multi-agent workflow..."
                ):

                    result = run_pipeline(
                        raw_df,
                        config
                    )

                st.session_state["result"] = result

                st.session_state["review_df"] = None
                st.session_state["recommendations"] = None
                st.session_state["published"] = False
                st.session_state["outputs"] = None

                st.success(
                    "AI cleaning workflow completed!"
                )

            except Exception as e:

                st.error(
                    f"Cleaning error: {e}"
                )

        # ==========================================
        # DISPLAY PROCESSING RESULTS
        # ==========================================

        if st.session_state["result"] is not None:

            result = st.session_state["result"]

            cleaned_df = result["cleaned_df"]

            validation = result["validation"]

            anomalies = result.get(
                "anomalies",
                {}
            )

            st.divider()

            # ==========================================
            # QUALITY ANALYTICS
            # ==========================================

            st.header("4. Data Quality Analytics")

            before = calculate_quality_metrics(
                raw_df
            )

            after = calculate_quality_metrics(
                cleaned_df
            )

            m1, m2, m3, m4 = st.columns(4)

            m1.metric(
                "Quality Score",
                f"{after['quality_score']}%",
                delta=f"{after['quality_score'] - before['quality_score']:.2f}%"
            )

            m2.metric(
                "Completeness",
                f"{after['completeness']}%"
            )

            m3.metric(
                "Uniqueness",
                f"{after['uniqueness']}%"
            )

            m4.metric(
                "Validity Proxy",
                f"{after['validity']}%"
            )

            comparison = pd.DataFrame({

                "Before Cleaning": [
                    before["completeness"],
                    before["uniqueness"],
                    before["validity"]
                ],

                "After Cleaning": [
                    after["completeness"],
                    after["uniqueness"],
                    after["validity"]
                ]

            }, index=[
                "Completeness",
                "Uniqueness",
                "Validity Proxy"
            ])

            st.subheader("Before vs After")

            st.bar_chart(comparison)

            st.subheader("Missing Value Analysis")

            missing_report = missing_value_report(
                raw_df
            )

            st.dataframe(
                missing_report,
                use_container_width=True
            )

            st.bar_chart(
                missing_report.set_index("Column")[
                    "Missing Percentage"
                ]
            )

            # ==========================================
            # CLEANED DATASET
            # ==========================================

            st.header("5. Cleaned Dataset")

            st.dataframe(
                cleaned_df.head(100),
                use_container_width=True
            )

            st.write(
                "Cleaned dataset shape:",
                cleaned_df.shape
            )

            # ==========================================
            # ANOMALY DETECTION
            # ==========================================

            st.header("6. Anomaly Detection")

            anomaly_list = anomalies.get(
                "anomalies",
                []
            )

            st.metric(
                "Total Anomaly Findings",
                len(anomaly_list)
            )

            if anomaly_list:

                anomaly_df = pd.DataFrame(
                    anomaly_list
                )

                st.warning(
                    "Suspicious records require investigation."
                )

                st.dataframe(
                    anomaly_df,
                    use_container_width=True
                )

            else:

                st.success(
                    "No anomalies detected by configured checks."
                )

            # ==========================================
            # VALIDATION
            # ==========================================

            st.header("7. Data Validation")

            if validation["passed"]:

                st.success(
                    "Basic validation passed."
                )

            else:

                st.error(
                    "Validation errors detected."
                )

            for error in validation.get("errors", []):

                st.error(error)

            for warning in validation.get("warnings", []):

                st.warning(warning)

            for issue in validation.get(
                "business_issues", []
            ):

                st.warning(
                    f"{issue['issue']}: {issue['count']} records"
                )

            # ==========================================
            # RECORD-LEVEL APPROVAL
            # ==========================================

            st.header("8. Record-Level Human Approval")

            if st.session_state["review_df"] is None:

                st.session_state["review_df"] = (
                    create_review_queue(anomalies)
                )

            review_df = st.session_state["review_df"]

            if review_df.empty:

                st.success(
                    "No records require manual review."
                )

            else:

                for idx, record in review_df.iterrows():

                    with st.expander(
                        f"Row {record['row']} | "
                        f"{record['reason']} | "
                        f"{record['severity']}"
                    ):

                        st.write(
                            "Column:",
                            record["column"]
                        )

                        st.write(
                            "Value:",
                            record["value"]
                        )

                        options = [
                            "Pending",
                            "Approved",
                            "Rejected",
                            "Investigate"
                        ]

                        decision = st.selectbox(
                            "Decision",
                            options,
                            index=options.index(
                                record["decision"]
                            ),
                            key=f"decision_{idx}"
                        )

                        comment = st.text_input(
                            "Reviewer comment",
                            value=record["reviewer_comment"],
                            key=f"comment_{idx}"
                        )

                        if st.button(
                            "Save decision",
                            key=f"save_{idx}"
                        ):

                            updated = (
                                st.session_state["review_df"]
                                .copy()
                            )

                            updated.loc[
                                idx,
                                "decision"
                            ] = decision

                            updated.loc[
                                idx,
                                "reviewer_comment"
                            ] = comment

                            st.session_state[
                                "review_df"
                            ] = updated

                            st.success(
                                "Decision saved!"
                            )

                            st.rerun()

                st.subheader("Review Summary")

                st.dataframe(
                    st.session_state[
                        "review_df"
                    ]["decision"].value_counts()
                )

                st.download_button(
                    "Download Review Decisions",
                    data=st.session_state[
                        "review_df"
                    ].to_csv(
                        index=False
                    ).encode("utf-8"),

                    file_name="review_decisions.csv",

                    mime="text/csv"
                )

            # ==========================================
            # AI RECOMMENDATIONS
            # ==========================================

            st.header("9. AI Correction Recommendations")

            if st.button(
                "🧠 Generate AI Recommendations"
            ):

                try:

                    with st.spinner(
                        "AI is analyzing detected issues..."
                    ):

                        recommendations = (
                            generate_recommendations(
                                anomalies,
                                result["profile"]
                            )
                        )

                    st.session_state[
                        "recommendations"
                    ] = recommendations

                except Exception as e:

                    st.error(
                        f"Recommendation error: {e}"
                    )

            recommendations = st.session_state[
                "recommendations"
            ]

            if recommendations is not None:

                if not recommendations:

                    st.success(
                        "No recommendations generated."
                    )

                for index, recommendation in enumerate(
                    recommendations
                ):

                    with st.expander(
                        f"AI Recommendation {index + 1}"
                    ):

                        st.write(
                            "**Issue:**",
                            recommendation["issue"]
                        )

                        st.write(
                            "**Recommended action:**",
                            recommendation[
                                "recommended_action"
                            ]
                        )

                        st.write(
                            "**Suggested value:**",
                            recommendation.get(
                                "suggested_value"
                            )
                        )

                        st.write(
                            "**Explanation:**",
                            recommendation["explanation"]
                        )

                        st.metric(
                            "AI Confidence",
                            f"{recommendation['confidence'] * 100:.0f}%"
                        )

                        st.warning(
                            "Human approval is required before applying corrections."
                        )

            # ==========================================
            # FINAL PUBLICATION APPROVAL
            # ==========================================

            st.header("10. Final Dataset Publication")

            st.info(
                "Review anomalies and recommendations before "
                "publishing the candidate dataset."
            )

            review_df = st.session_state["review_df"]

            unresolved = (
                not review_df.empty
                and review_df["decision"].isin(
                    ["Pending", "Investigate"]
                ).any()
            )

            rejected = (
                not review_df.empty
                and review_df["decision"].eq(
                    "Rejected"
                ).any()
            )

            if not validation["passed"]:

                st.error(
                    "Publication blocked: validation errors exist."
                )

            elif unresolved or rejected:

                st.warning(
                    "Resolve all pending, investigation and rejected "
                    "review items before publication."
                )

            else:

                if st.button(
                    "✅ Approve and Publish Dataset",
                    type="primary"
                ):

                    try:

                        output_dir = Path(
                            config.get(
                                "output_dir",
                                "data/cleaned"
                            )
                        )

                        output_dir.mkdir(
                            parents=True,
                            exist_ok=True
                        )

                        report = result.get(
                            "report",
                            {}
                        )

                        report["human_approval"] = {
                            "approved": True,
                            "review_decisions": (
                                review_df.to_dict(
                                    orient="records"
                                )
                            )
                        }

                        outputs = save_outputs(
                            cleaned_df,
                            report,
                            str(output_dir),
                            st.session_state["source_name"]
                        )

                        st.session_state[
                            "published"
                        ] = True

                        st.session_state[
                            "outputs"
                        ] = outputs

                        st.success(
                            "Dataset published successfully!"
                        )

                    except Exception as e:

                        st.error(
                            f"Publication error: {e}"
                        )

            # ==========================================
            # DOWNLOAD RESULTS
            # ==========================================

            if st.session_state["published"]:

                st.header("11. Download Cleaned Dataset")

                csv_data = cleaned_df.to_csv(
                    index=False
                ).encode("utf-8")

                excel_buffer = BytesIO()

                cleaned_df.to_excel(
                    excel_buffer,
                    index=False
                )

                st.download_button(
                    "⬇ Download Cleaned CSV",

                    data=csv_data,

                    file_name="cleaned_dataset.csv",

                    mime="text/csv"
                )

                st.download_button(
                    "⬇ Download Cleaned Excel",

                    data=excel_buffer.getvalue(),

                    file_name="cleaned_dataset.xlsx",

                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                )

                st.success(
                    "Your cleaned dataset is ready!"
                )

                st.json(
                    st.session_state["outputs"]
                )

    except Exception as e:

        st.error(
            f"Application error: {e}"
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
        6. Review individual records.
        7. Generate AI correction recommendations.
        8. Approve publication.
        9. Download the cleaned dataset.
        """
    )
