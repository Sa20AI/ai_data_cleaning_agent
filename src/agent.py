
from __future__ import annotations

import json
import os
import time

from pathlib import Path
from typing import Any, TypedDict

import pandas as pd

from langgraph.graph import StateGraph, END
from pydantic import BaseModel, Field

from .cleaning import clean_dataframe
from .profiling import profile_dataframe
from .validation import validate_dataframe
from .reporting import build_report
from .anomaly_detection import detect_anomalies
from .root_cause_agent import analyze_root_causes
from .drift_detection import detect_drift, load_baseline
from .drift_recommendation_agent import (
    generate_drift_recommendations,
)

from .monitoring import (
    monitor_execution,
    log_pipeline_start,
    log_pipeline_success,
    log_pipeline_failure,
    log_dataset_audit,
)


# =====================================================
# CLEANING PLAN
# =====================================================

class CleaningPlan(BaseModel):

    summary: str = "Conservative cleaning plan"

    trim_strings: bool = True

    normalize_column_names: bool = True

    drop_exact_duplicates: bool = True

    parse_dates: list[str] = Field(default_factory=list)

    numeric_columns: list[str] = Field(default_factory=list)

    category_mappings: dict[str, dict[str, str]] = Field(
        default_factory=dict
    )

    preserve_missing_values: bool = True

    warnings: list[str] = Field(default_factory=list)


# =====================================================
# LANGGRAPH STATE
# =====================================================

class AgentState(TypedDict, total=False):

    df: pd.DataFrame

    config: dict[str, Any]

    profile: dict[str, Any]

    plan: dict[str, Any]

    cleaned_df: pd.DataFrame

    cleaning_audit: dict[str, Any]

    validation: dict[str, Any]

    anomalies: dict[str, Any]

    drift_result: dict[str, Any]

    drift_recommendations: dict[str, Any]

    root_cause_result: dict[str, Any]

    report: dict[str, Any]

    repair_round: int

    status: str

    error: str


# =====================================================
# 1. HEURISTIC CLEANING PLAN
# =====================================================

def _heuristic_plan(profile, config):

    options = config.get("cleaning", {})

    return CleaningPlan(
        summary="Configured conservative cleaning",

        trim_strings=options.get(
            "trim_strings", True
        ),

        normalize_column_names=options.get(
            "normalize_column_names", True
        ),

        drop_exact_duplicates=options.get(
            "drop_exact_duplicates", True
        ),

        parse_dates=options.get(
            "date_columns",
            options.get("parse_dates", [])
        ),

        numeric_columns=options.get(
            "numeric_columns", []
        ),

        category_mappings=options.get(
            "category_mappings", {}
        ),

        preserve_missing_values=(
            options.get(
                "default_missing_strategy",
                "preserve"
            ) == "preserve"
        ),

        warnings=[
            "Review conversions and missing-value strategies."
        ],
    )


# =====================================================
# 2. AI CLEANING PLAN
# =====================================================

def _make_plan(profile, config):

    if (
        not config.get("llm_enabled", True)
        or not os.getenv("OPENAI_API_KEY")
    ):

        return _heuristic_plan(
            profile,
            config
        )

    try:

        from langchain_openai import ChatOpenAI

        llm = ChatOpenAI(
            model=os.getenv(
                "OPENAI_MODEL",
                "gpt-4.1-mini"
            ),
            temperature=0,
        )

        prompt = (
            "Propose conservative data cleaning. "
            "Never invent missing values, never generate "
            "executable code, and only reference profiled "
            "columns. Keep missing values unchanged unless "
            "configured otherwise.\n"
            +
            json.dumps(
                {
                    "profile": profile,
                    "config": config.get(
                        "cleaning", {}
                    ),
                },
                default=str,
            )
        )

        return llm.with_structured_output(
            CleaningPlan
        ).invoke(prompt)

    except Exception as exc:

        plan = _heuristic_plan(
            profile,
            config
        )

        plan.warnings.append(
            f"LLM planner fallback: {type(exc).__name__}"
        )

        return plan


# =====================================================
# 3. PROFILING NODE
# =====================================================

def profile_node(state):

    with monitor_execution("Profiling Agent"):

        profile = profile_dataframe(
            state["df"]
        )

        return {
            "profile": profile
        }


# =====================================================
# 4. PLANNING NODE
# =====================================================

def planning_node(state):

    with monitor_execution("Planning Agent"):

        plan = _make_plan(
            state["profile"],
            state["config"],
        )

        return {
            "plan": plan.model_dump()
        }


# =====================================================
# 5. CLEANING NODE
# =====================================================

def cleaning_node(state):

    with monitor_execution("Cleaning Agent"):

        original_df = state["df"]

        plan = dict(
            state.get("plan", {})
        )

        # Explicit cleaning configuration takes precedence.
        plan.update(
            state["config"].get(
                "cleaning", {}
            )
        )

        cleaned_df, audit = clean_dataframe(
            original_df,
            plan,
        )

        log_dataset_audit(
            operation="Data cleaning",
            rows_before=len(original_df),
            rows_after=len(cleaned_df),
            columns_before=len(original_df.columns),
            columns_after=len(cleaned_df.columns)
        )

        return {
            "cleaned_df": cleaned_df,
            "cleaning_audit": audit,
            "plan": plan,
        }


# =====================================================
# 6. VALIDATION NODE
# =====================================================

def validation_node(state):

    with monitor_execution("Validation Agent"):

        validation = validate_dataframe(
            state["df"],
            state["cleaned_df"],
            state["plan"],
        )

        return {
            "validation": validation
        }


# =====================================================
# 7. ANOMALY DETECTION NODE
# =====================================================

def anomaly_node(state):

    with monitor_execution("Anomaly Detection Agent"):

        anomalies = detect_anomalies(
            state["cleaned_df"]
        )

        return {
            "anomalies": anomalies
        }


# =====================================================
# 8. DATA DRIFT DETECTION NODE
# =====================================================

def drift_node(state):

    with monitor_execution("Data Drift Detection Agent"):

        config = state.get("config", {})

        drift_config = config.get(
            "drift_detection",
            {}
        )

        if not drift_config.get("enabled", True):

            return {
                "drift_result": {
                    "overall_status": "Disabled",
                    "drift_detected": False,
                    "total_drift_issues": 0,
                    "severity_counts": {},
                    "drift_results": [],
                    "message": "Data drift detection is disabled."
                }
            }

        baseline_name = drift_config.get(
            "baseline_name"
        )

        if not baseline_name:

            source_path = (
                config.get("source", {}).get("path")
                or "uploaded_dataset"
            )

            baseline_name = Path(
                source_path
            ).stem

        if not baseline_name:
            baseline_name = "uploaded_dataset"

        cleaned_df = state["cleaned_df"]

        try:

            baseline = load_baseline(
                baseline_name
            )

        except FileNotFoundError:

            return {
                "drift_result": {
                    "dataset_name": baseline_name,
                    "overall_status": "Baseline Not Found",
                    "drift_detected": False,
                    "total_drift_issues": 0,
                    "severity_counts": {},
                    "added_columns": [],
                    "removed_columns": [],
                    "drift_results": [],
                    "message": (
                        "No baseline exists for this dataset. "
                        "Create a baseline from the cleaned dataset "
                        "using the Streamlit application."
                    )
                }
            }

        drift_result = detect_drift(
            cleaned_df,
            baseline,
        )

        drift_result["message"] = (
            "Current cleaned dataset compared against "
            "the saved historical baseline."
        )

        return {
            "drift_result": drift_result
        }


# =====================================================
# 9. DRIFT RECOMMENDATION NODE
# =====================================================

def drift_recommendation_node(state):

    with monitor_execution("Drift Recommendation Agent"):

        drift_result = state.get(
            "drift_result",
            {}
        )

        recommendations = generate_drift_recommendations(
            drift_result
        )

        return {
            "drift_recommendations": recommendations
        }


# =====================================================
# 10. ROOT CAUSE ANALYSIS NODE
# =====================================================

def root_cause_node(state):

    with monitor_execution("Root Cause Analysis Agent"):

        cleaned_df = state.get(
            "cleaned_df"
        )

        anomaly_result = state.get(
            "anomalies", {}
        )

        root_cause_result = analyze_root_causes(
            cleaned_df,
            anomaly_result
        )

        return {
            "root_cause_result": root_cause_result
        }


# =====================================================
# 11. SUPERVISOR NODE
# =====================================================

def supervisor_node(state):

    with monitor_execution("Supervisor Agent"):

        validation = state.get(
            "validation", {}
        )

        if validation.get("passed", False):

            return {
                "status": "passed"
            }

        rounds = state.get(
            "repair_round", 0
        )

        if rounds < state["config"].get(
            "max_repair_rounds", 1
        ):

            safe_plan = dict(
                state["plan"]
            )

            safe_plan.update({
                "category_mappings": {},
                "numeric_columns": [],
                "date_columns": [],
                "parse_dates": [],
                "numeric_ranges": {},
                "missing_strategies": {},
                "default_missing_strategy": "preserve",
            })

            return {
                "plan": safe_plan,
                "repair_round": rounds + 1,
                "status": "retry",
            }

        return {
            "status": "needs_review"
        }


# =====================================================
# 12. REPORTING NODE
# =====================================================

def report_node(state):

    with monitor_execution("Reporting Agent"):

        report = build_report(
            state["profile"],
            state["plan"],
            state["validation"],
            state.get("repair_round", 0),
            state.get("anomalies", {}),
            state.get("cleaning_audit", {}),
        )

        report["root_cause_analysis"] = state.get(
            "root_cause_result",
            {}
        )

        report["data_drift_analysis"] = state.get(
            "drift_result",
            {}
        )

        report["drift_recommendations"] = state.get(
            "drift_recommendations",
            {}
        )

        return {
            "report": report
        }


# =====================================================
# 13. CONDITIONAL ROUTING
# =====================================================

def route(state):

    if state.get("status") == "retry":
        return "clean"

    return "report"


# =====================================================
# 14. BUILD LANGGRAPH WORKFLOW
# =====================================================

def build_graph():

    graph = StateGraph(
        AgentState
    )

    graph.add_node(
        "profile",
        profile_node
    )

    graph.add_node(
        "plan",
        planning_node
    )

    graph.add_node(
        "clean",
        cleaning_node
    )

    graph.add_node(
        "validate",
        validation_node
    )

    graph.add_node(
        "anomaly",
        anomaly_node
    )

    graph.add_node(
        "drift",
        drift_node
    )

    graph.add_node(
        "drift_recommendation",
        drift_recommendation_node
    )

    graph.add_node(
        "root_cause",
        root_cause_node
    )

    graph.add_node(
        "supervisor",
        supervisor_node
    )

    graph.add_node(
        "report",
        report_node
    )

    graph.set_entry_point(
        "profile"
    )

    graph.add_edge(
        "profile",
        "plan"
    )

    graph.add_edge(
        "plan",
        "clean"
    )

    graph.add_edge(
        "clean",
        "validate"
    )

    graph.add_edge(
        "validate",
        "anomaly"
    )

    graph.add_edge(
        "anomaly",
        "drift"
    )

    graph.add_edge(
        "drift",
        "drift_recommendation"
    )

    graph.add_edge(
        "drift_recommendation",
        "root_cause"
    )

    graph.add_edge(
        "root_cause",
        "supervisor"
    )

    graph.add_conditional_edges(
        "supervisor",
        route,
        {
            "clean": "clean",
            "report": "report",
        },
    )

    graph.add_edge(
        "report",
        END
    )

    return graph.compile()


# =====================================================
# 15. RUN PIPELINE WITH MONITORING
# =====================================================

def run_pipeline(df, config):

    start_time = time.perf_counter()

    try:

        if df is None:
            raise ValueError(
                "Input dataset cannot be None."
            )

        if not isinstance(df, pd.DataFrame):
            raise TypeError(
                "Input must be a pandas DataFrame."
            )

        if df.empty:
            raise ValueError(
                "Input dataset cannot be empty."
            )

        if not isinstance(config, dict):
            raise TypeError(
                "Configuration must be a dictionary."
            )

        dataset_name = config.get(
            "source", {}
        ).get(
            "path",
            "Uploaded dataset"
        )

        log_pipeline_start(dataset_name)

        graph = build_graph()

        result = graph.invoke({
            "df": df,
            "config": config,
            "repair_round": 0,
        })

        execution_time = (
            time.perf_counter() - start_time
        )

        log_pipeline_success(
            execution_time,
            (
                f"Status: {result.get('status', 'Unknown')} | "
                f"Rows processed: {len(df)}"
            )
        )

        return result

    except Exception as error:

        execution_time = (
            time.perf_counter() - start_time
        )

        log_pipeline_failure(
            execution_time,
            error
        )

        raise
