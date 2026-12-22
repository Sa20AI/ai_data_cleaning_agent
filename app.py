
import json
from pathlib import Path
from io import BytesIO

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from src.agent import run_pipeline
from src.connectors import save_outputs

load_dotenv()

st.set_page_config(
    page_title="AI Data Cleaning Agent",
    page_icon="🤖",
    layout="wide"
)

# -------------------------------
# APPLICATION HEADER
# -------------------------------

st.title("🤖 AI Data Cleaning Agent")
st.caption(
    "Multi-agent data quality platform | Python + LangGraph"
)

st.divider()

# -------------------------------
# SIDEBAR
# -------------------------------

st.sidebar.header("Configuration")

llm_enabled = st.sidebar.toggle(
    "Enable AI planning",
    value=True
)

st.sidebar.info(
    "Upload a dataset, profile it, clean it, "
    "inspect anomalies and approve publication."
)

# -------------------------------
# FILE UPLOAD
# -------------------------------

st.header("1. Upload Dataset")

uploaded_file = st.file_uploader(
    "Upload CSV or Excel file",
    type=["csv", "xlsx", "xls"]
)

if uploaded_file is not None:

    try:
        if uploaded_file.name.lower().endswith(".csv"):
            raw_df = pd.read_csv(uploaded_file)
        else:
            raw_df = pd.read_excel(uploaded_file)

        st.success("Dataset uploaded successfully!")

        st.subheader("Original Dataset")
        st.dataframe(raw_df.head(20), use_container_width=True)

        st.write("Dataset dimensions:", raw_df.shape)

        # -------------------------------
        # DATA PROFILING
        # -------------------------------

        st.header("2. Data Profiling")

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Total Rows", len(raw_df))
        col2.metric("Total Columns", len(raw_df.columns))
        col3.metric(
            "Missing Values",
            int(raw_df.isna().sum().sum())
        )
        col4.metric(
            "Duplicate Rows",
            int(raw_df.duplicated().sum())
        )

        with st.expander("View column information"):
            profile = pd.DataFrame({
                "Column": raw_df.columns,
                "Data Type": raw_df.dtypes.astype(str).values,
                "Missing Values": raw_df.isna().sum().values,
                "Unique Values": raw_df.nunique().values
            })

            st.dataframe(profile, use_container_width=True)

        # -------------------------------
        # RUN AI AGENTS
        # -------------------------------

        st.header("3. AI Data Cleaning")

        if st.button(
            "🚀 Run AI Data Cleaning Agents",
            type="primary"
        ):

            try:
                config_path = Path("config.json")

                config = json.loads(
                    config_path.read_text(encoding="utf-8")
                )

                config["llm_enabled"] = (
                    llm_enabled
                    and bool(__import__("os").getenv("OPENAI_API_KEY"))
                )

                with st.spinner(
                    "AI agents are analyzing and cleaning your dataset..."
                ):

                    result = run_pipeline(raw_df, config)

                st.session_state["result"] = result
                st.session_state["source_name"] = (
                    Path(uploaded_file.name).stem
                )

                st.success("AI cleaning workflow completed!")

            except Exception as e:
                st.error(f"Processing error: {e}")

        # -------------------------------
        # DISPLAY RESULTS
        # -------------------------------

        if "result" in st.session_state:

            result = st.session_state["result"]

            cleaned_df = result["cleaned_df"]
            validation = result["validation"]
            anomalies = result.get("anomalies", {})

            st.header("4. Cleaning Results")

            a, b, c = st.columns(3)

            a.metric("Original Rows", len(raw_df))
            b.metric("Cleaned Rows", len(cleaned_df))
            c.metric(
                "Anomalies",
                anomalies.get("total_anomalies", 0)
            )

            st.subheader("Cleaned Dataset")

            st.dataframe(
                cleaned_df.head(50),
                use_container_width=True
            )

            # -------------------------------
            # ANOMALIES
            # -------------------------------

            st.header("5. Anomaly Detection")

            anomaly_list = anomalies.get("anomalies", [])

            if anomaly_list:

                anomaly_df = pd.DataFrame(anomaly_list)

                st.warning(
                    f"{len(anomaly_df)} anomaly findings detected."
                )

                st.dataframe(
                    anomaly_df,
                    use_container_width=True
                )

            else:
                st.success("No anomalies detected by configured checks.")

            # -------------------------------
            # VALIDATION
            # -------------------------------

            st.header("6. Validation Results")

            if validation["passed"]:
                st.success("Basic validation passed.")
            else:
                st.error("Validation errors detected.")

            for error in validation.get("errors", []):
                st.error(error)

            for warning in validation.get("warnings", []):
                st.warning(warning)

            # -------------------------------
            # HUMAN APPROVAL
            # -------------------------------

            st.header("7. Human Approval")

            st.info(
                "Review the candidate dataset and anomaly findings "
                "before approving publication."
            )

            if validation["passed"]:

                if st.button(
                    "✅ Approve and Publish Dataset",
                    type="primary"
                ):

                    try:
                        output_dir = Path("data/cleaned")
                        output_dir.mkdir(
                            parents=True,
                            exist_ok=True
                        )

                        report = result.get("report", {})

                        report["human_approval"] = {
                            "approved": True,
                            "status": "approved"
                        }

                        outputs = save_outputs(
                            cleaned_df,
                            report,
                            str(output_dir),
                            st.session_state["source_name"]
                        )

                        st.session_state["published"] = True
                        st.session_state["outputs"] = outputs

                        st.success("Dataset successfully published!")

                    except Exception as e:
                        st.error(f"Publishing error: {e}")

            else:
                st.warning(
                    "Publication is blocked until validation errors are resolved."
                )

            # -------------------------------
            # DOWNLOAD
            # -------------------------------

            if st.session_state.get("published", False):

                st.header("8. Download Cleaned Dataset")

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

                st.json(result.get("report", {}))

    except Exception as e:
        st.error(f"Could not read uploaded dataset: {e}")

else:

    st.info("Upload a CSV or Excel file to get started.")
