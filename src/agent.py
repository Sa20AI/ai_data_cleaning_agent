from __future__ import annotations

from langgraph import graph
from .anomaly_detection import detect_anomalies

import json
import os
from typing import Any, TypedDict

import pandas as pd
from langgraph.graph import StateGraph, END
from pydantic import BaseModel, Field

from .cleaning import apply_cleaning_plan
from .profiling import profile_dataframe
from .validation import validate_dataframe
from .reporting import build_report


class CleaningPlan(BaseModel):
    summary: str = Field(description="Short explanation of the proposed cleaning.")
    trim_strings: bool = True
    normalize_column_names: bool = True
    drop_exact_duplicates: bool = True
    parse_dates: list[str] = Field(default_factory=list)
    numeric_columns: list[str] = Field(default_factory=list)
    category_mappings: dict[str, dict[str, str]] = Field(default_factory=dict)
    preserve_missing_values: bool = True
    warnings: list[str] = Field(default_factory=list)


class AgentState(TypedDict, total=False):
    df: pd.DataFrame
    config: dict[str, Any]
    profile: dict[str, Any]
    plan: dict[str, Any]
    cleaned_df: pd.DataFrame
    validation: dict[str, Any]
    anomalies: dict
    report: dict[str, Any]
    repair_round: int
    status: str
    error: str
    


def _heuristic_plan(profile: dict, config: dict) -> CleaningPlan:
    opts = config.get("cleaning", {})
    return CleaningPlan(
        summary="Conservative rule-based plan; no LLM plan was used.",
        trim_strings=opts.get("trim_strings", True),
        normalize_column_names=opts.get("normalize_column_names", True),
        drop_exact_duplicates=opts.get("drop_exact_duplicates", True),
        parse_dates=opts.get("date_columns", []),
        numeric_columns=opts.get("numeric_columns", []),
        category_mappings=opts.get("category_mappings", {}),
        preserve_missing_values=opts.get("missing_values", "preserve") == "preserve",
        warnings=["Review inferred types and any configured category mappings."]
    )


def _make_plan(profile: dict, config: dict) -> CleaningPlan:
    if not config.get("llm_enabled", True) or not os.getenv("OPENAI_API_KEY"):
        return _heuristic_plan(profile, config)

    try:
        from langchain_openai import ChatOpenAI
        model_name = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
        llm = ChatOpenAI(model=model_name, temperature=0)
        structured = llm.with_structured_output(CleaningPlan)
        prompt = (
            "You are a cautious data quality planner. Propose only reversible, "
            "low-risk cleaning actions. Never invent missing values, infer identity, "
            "or recommend dropping rows except exact duplicates. Only refer to "
            "columns present in the profile. Do not create category mappings unless "
            "the profile provides clear evidence. Keep missing values unchanged.\n\n"
            f"Dataset profile:\n{json.dumps(profile, default=str)}\n\n"
            f"User cleaning preferences:\n{json.dumps(config.get('cleaning', {}), default=str)}"
        )
        plan = structured.invoke(prompt)
        # Keep the user's explicit controls authoritative.
        prefs = config.get("cleaning", {})
        if "date_columns" in prefs:
            plan.parse_dates = prefs["date_columns"]
        if "numeric_columns" in prefs:
            plan.numeric_columns = prefs["numeric_columns"]
        if "category_mappings" in prefs:
            plan.category_mappings = prefs["category_mappings"]
        return plan
    except Exception as exc:
        fallback = _heuristic_plan(profile, config)
        fallback.warnings.append(f"LLM planner unavailable; used conservative fallback ({type(exc).__name__}).")
        return fallback


def profile_node(state: AgentState) -> AgentState:
    return {"profile": profile_dataframe(state["df"])}


def planning_node(state: AgentState) -> AgentState:
    plan = _make_plan(state["profile"], state["config"])
    return {"plan": plan.model_dump()}


def cleaning_node(state: AgentState) -> AgentState:
    cleaned = apply_cleaning_plan(state["df"], state["plan"])
    return {"cleaned_df": cleaned}


def validation_node(state: AgentState) -> AgentState:
    result = validate_dataframe(state["df"], state["cleaned_df"], state["plan"])
    return {"validation": result}

def anomaly_node(state: AgentState) -> AgentState:

    anomalies = detect_anomalies(
        state["cleaned_df"]
    )

    return {
        "anomalies": anomalies
    }


def supervisor_node(state: AgentState) -> AgentState:
    validation = state["validation"]
    if validation["passed"]:
        return {"status": "passed"}
    rounds = state.get("repair_round", 0)
    max_rounds = state["config"].get("max_repair_rounds", 1)
    if rounds < max_rounds:
        # Current repair is deliberately conservative: retry without AI-proposed
        # category mappings or type coercions, preserving the original values.
        safe_plan = dict(state["plan"])
        safe_plan["category_mappings"] = {}
        safe_plan["numeric_columns"] = []
        safe_plan["parse_dates"] = []
        safe_plan["trim_strings"] = True
        safe_plan["normalize_column_names"] = True
        safe_plan["drop_exact_duplicates"] = True
        return {"plan": safe_plan, "repair_round": rounds + 1, "status": "retry"}
    return {"status": "needs_review"}


def report_node(state: AgentState) -> AgentState:

    report = build_report(
        state["profile"],
        state["plan"],
        state["validation"],
        state.get("repair_round", 0),
        state.get("anomalies", {})
    )

    return {"report": report}


def _route_after_supervisor(state: AgentState) -> str:
    return "clean" if state["status"] == "retry" else "report"


def build_graph():
    graph = StateGraph(AgentState)
    graph.add_node("profile", profile_node)
    graph.add_node("plan", planning_node)
    graph.add_node("clean", cleaning_node)
    graph.add_node("validate", validation_node)
    graph.add_node("supervisor", supervisor_node)
    graph.add_node("report", report_node)
    graph.add_node("anomaly", anomaly_node)

    graph.set_entry_point("profile")
    graph.add_edge("profile", "plan")
    graph.add_edge("plan", "clean")
    graph.add_edge("clean", "validate")
    graph.add_edge("validate", "anomaly")
    graph.add_edge("anomaly", "supervisor")
    graph.add_conditional_edges("supervisor", _route_after_supervisor, {
        "clean": "clean",
        "report": "report"
    })
    graph.add_edge("report", END)
    return graph.compile()


def run_pipeline(df: pd.DataFrame, config: dict) -> AgentState:
    app = build_graph()
    return app.invoke({
        "df": df,
        "config": config,
        "repair_round": 0
    })
