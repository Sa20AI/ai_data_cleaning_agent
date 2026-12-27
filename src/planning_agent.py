
from __future__ import annotations

from typing import Any
import re


# =========================================================
# PLANNING CONFIGURATION
# =========================================================

PLANNER_VERSION = "1.0"

SAFE_ACTIONS = {
    "normalize_column_names",
    "normalize_text",
    "standardize_missing_values",
    "parse_configured_numeric_columns",
    "parse_configured_date_columns",
    "apply_configured_category_mappings",
    "apply_configured_boolean_mappings",
}

REVIEW_ACTIONS = {
    "drop_exact_duplicates",
    "fill_missing_values",
    "clip_numeric_ranges",
    "drop_all_empty_columns",
    "drop_constant_columns",
    "infer_numeric_conversion",
    "infer_date_conversion",
    "investigate_duplicate_identifiers",
    "review_invalid_values",
}


# =========================================================
# GENERAL HELPERS
# =========================================================

def _normalize_name(value: Any) -> str:
    return re.sub(
        r"[^a-z0-9]+",
        "_",
        str(value).strip().lower()
    ).strip("_")


def _get_cleaning_config(config: dict) -> dict:
    cleaning = config.get("cleaning", {})

    if not isinstance(cleaning, dict):
        raise TypeError(
            "The cleaning configuration must be a dictionary."
        )

    return cleaning


def _get_column_profile(profile: dict) -> list[dict]:
    columns = profile.get("columns_profile", [])

    if not isinstance(columns, list):
        return []

    return [
        column
        for column in columns
        if isinstance(column, dict)
    ]


def _find_column_profile(
    columns: list[dict],
    column_name: str
) -> dict | None:

    target = _normalize_name(column_name)

    for column in columns:
        if _normalize_name(column.get("name", "")) == target:
            return column

    return None


# =========================================================
# DECISION AND RISK HELPERS
# =========================================================

def _add_decision(
    decisions: list[dict],
    action: str,
    reason: str,
    risk: str,
    confidence: float,
    requires_approval: bool,
    column: str | None = None,
    status: str = "recommended",
):
    decisions.append({
        "action": action,
        "column": column,
        "reason": reason,
        "risk": risk,
        "confidence": round(
            max(0.0, min(1.0, confidence)),
            2
        ),
        "requires_approval": requires_approval,
        "status": status,
    })


def _overall_risk(decisions: list[dict]) -> str:

    risks = [
        decision["risk"]
        for decision in decisions
    ]

    if "high" in risks:
        return "high"

    if "medium" in risks:
        return "medium"

    return "low"


def _overall_confidence(decisions: list[dict]) -> float:

    if not decisions:
        return 1.0

    return round(
        sum(
            item["confidence"]
            for item in decisions
        ) / len(decisions),
        2
    )


# =========================================================
# CONFIGURATION VALIDATION
# =========================================================

def _validate_configuration(cleaning: dict) -> list[str]:

    warnings = []

    keep = cleaning.get("duplicate_keep", "first")

    if keep not in {"first", "last", False}:
        warnings.append(
            "Unsupported duplicate_keep setting. "
            "Expected 'first', 'last', or false."
        )

    default_strategy = cleaning.get(
        "default_missing_strategy",
        "preserve"
    )

    supported_strategies = {
        "preserve",
        "constant",
        "mean",
        "median",
        "mode",
        "ffill",
        "bfill",
        "interpolate",
        "drop_rows",
        "drop_column",
    }

    if default_strategy not in supported_strategies:
        warnings.append(
            f"Unsupported default missing strategy: "
            f"{default_strategy}"
        )

    for column, specification in cleaning.get(
        "missing_strategies",
        {}
    ).items():

        strategy = (
            specification.get("strategy", "preserve")
            if isinstance(specification, dict)
            else specification
        )

        if strategy not in supported_strategies:
            warnings.append(
                f"Unsupported missing strategy "
                f"{strategy!r} for column {column!r}."
            )

    return warnings


# =========================================================
# BUILD CONFIGURATION-BASED CLEANING PLAN
# =========================================================

def _build_cleaning_plan(
    profile: dict,
    config: dict,
) -> dict:

    cleaning = _get_cleaning_config(config)

    # Only pass settings supported by clean_dataframe().
    supported_keys = {
        "normalize_column_names",
        "normalize_text",
        "collapse_whitespace",
        "standardize_missing_values",
        "missing_tokens",
        "drop_exact_duplicates",
        "duplicate_subset",
        "duplicate_keep",
        "numeric_columns",
        "decimal_separator",
        "thousands_separator",
        "date_columns",
        "parse_dates",
        "dayfirst",
        "date_format",
        "boolean_mappings",
        "category_mappings",
        "default_missing_strategy",
        "missing_strategies",
        "missing_constant_value",
        "numeric_ranges",
        "drop_all_empty_columns",
        "drop_constant_columns",
    }

    plan = {
        key: value
        for key, value in cleaning.items()
        if key in supported_keys
    }

    # Safe defaults.
    plan.setdefault("normalize_column_names", True)
    plan.setdefault("normalize_text", True)
    plan.setdefault("collapse_whitespace", True)
    plan.setdefault("standardize_missing_values", True)
    plan.setdefault("drop_exact_duplicates", True)
    plan.setdefault("duplicate_keep", "first")
    plan.setdefault("numeric_columns", [])
    plan.setdefault("date_columns", [])
    plan.setdefault("missing_strategies", {})
    plan.setdefault("default_missing_strategy", "preserve")

    return plan


# =========================================================
# ANALYZE CONFIGURED ACTIONS
# =========================================================

def _analyze_configured_actions(
    plan: dict,
    decisions: list[dict],
):

    if plan.get("normalize_column_names"):
        _add_decision(
            decisions,
            "normalize_column_names",
            "Normalize column names according to configuration.",
            "low",
            0.99,
            False,
            status="approved_by_configuration",
        )

    if plan.get("normalize_text"):
        _add_decision(
            decisions,
            "normalize_text",
            "Normalize whitespace and text formatting.",
            "low",
            0.98,
            False,
            status="approved_by_configuration",
        )

    if plan.get("standardize_missing_values"):
        _add_decision(
            decisions,
            "standardize_missing_values",
            "Convert configured missing-value tokens to null values.",
            "low",
            0.98,
            False,
            status="approved_by_configuration",
        )

    numeric_columns = plan.get("numeric_columns", [])

    if numeric_columns:
        _add_decision(
            decisions,
            "parse_configured_numeric_columns",
            "Parse explicitly configured numeric columns.",
            "medium",
            0.95,
            False,
            status="approved_by_configuration",
        )

    date_columns = (
        plan.get("date_columns")
        or plan.get("parse_dates", [])
    )

    if date_columns:
        _add_decision(
            decisions,
            "parse_configured_date_columns",
            "Parse explicitly configured date columns.",
            "medium",
            0.95,
            False,
            status="approved_by_configuration",
        )

    if plan.get("category_mappings"):
        _add_decision(
            decisions,
            "apply_configured_category_mappings",
            "Apply explicitly configured category mappings.",
            "medium",
            0.95,
            False,
            status="approved_by_configuration",
        )

    if plan.get("boolean_mappings"):
        _add_decision(
            decisions,
            "apply_configured_boolean_mappings",
            "Apply explicitly configured boolean mappings.",
            "medium",
            0.95,
            False,
            status="approved_by_configuration",
        )

    if plan.get("drop_exact_duplicates"):
        _add_decision(
            decisions,
            "drop_exact_duplicates",
            "Remove exact duplicate records according to configuration.",
            "medium",
            0.99,
            True,
            status="configured_requires_review",
        )

    if (
        plan.get("default_missing_strategy") != "preserve"
        or plan.get("missing_strategies")
    ):
        _add_decision(
            decisions,
            "fill_missing_values",
            "Apply explicitly configured missing-value strategies.",
            "high",
            0.95,
            True,
            status="configured_requires_review",
        )

    if plan.get("numeric_ranges"):
        _add_decision(
            decisions,
            "clip_numeric_ranges",
            "Apply configured numeric range clipping.",
            "high",
            0.95,
            True,
            status="configured_requires_review",
        )

    if plan.get("drop_all_empty_columns"):
        _add_decision(
            decisions,
            "drop_all_empty_columns",
            "Remove columns containing only missing values.",
            "high",
            0.99,
            True,
            status="configured_requires_review",
        )

    if plan.get("drop_constant_columns"):
        _add_decision(
            decisions,
            "drop_constant_columns",
            "Remove columns containing only one distinct value.",
            "high",
            0.99,
            True,
            status="configured_requires_review",
        )


# =========================================================
# ANALYZE PROFILING INTELLIGENCE
# =========================================================

def _analyze_profile(
    profile: dict,
    cleaning_plan: dict,
    decisions: list[dict],
):

    columns = _get_column_profile(profile)

    configured_numeric = {
        _normalize_name(column)
        for column in cleaning_plan.get("numeric_columns", [])
    }

    configured_dates = {
        _normalize_name(column)
        for column in (
            cleaning_plan.get("date_columns")
            or cleaning_plan.get("parse_dates", [])
        )
    }

    configured_mappings = {
        _normalize_name(column)
        for column in cleaning_plan.get("category_mappings", {})
    }

    for column in columns:

        name = str(column.get("name", ""))
        semantic_type = column.get(
            "semantic_type",
            "unknown"
        )

        risks = column.get("quality_risks", [])
        patterns = column.get("patterns", [])

        normalized_name = _normalize_name(name)

        # Recommend numeric conversion, but do not execute
        # unless explicitly configured.
        if (
            semantic_type in {"numeric", "monetary", "percentage"}
            and normalized_name not in configured_numeric
            and not str(column.get("dtype", "")).startswith(
                ("int", "float", "uint")
            )
        ):
            _add_decision(
                decisions,
                "infer_numeric_conversion",
                "This column appears numeric but is not configured "
                "for numeric parsing. Review before converting.",
                "medium",
                0.80,
                True,
                column=name,
            )

        # Recommend date parsing, but do not execute automatically.
        if (
            semantic_type == "date"
            and normalized_name not in configured_dates
        ):
            _add_decision(
                decisions,
                "infer_date_conversion",
                "This column appears to contain dates but is not "
                "configured for date parsing.",
                "medium",
                0.80,
                True,
                column=name,
            )

        for risk in risks:

            risk_name = risk.get("risk", "unknown")
            severity = risk.get("severity", "medium")
            reason = risk.get(
                "message",
                "A data quality risk was detected."
            )

            _add_decision(
                decisions,
                "review_invalid_values",
                f"{risk_name}: {reason}",
                severity,
                0.90,
                True,
                column=name,
            )

        for pattern in patterns:

            _add_decision(
                decisions,
                "review_invalid_values",
                (
                    f"Detected pattern: "
                    f"{pattern.get('type', 'unknown')}."
                ),
                "medium",
                0.85,
                True,
                column=name,
            )

        # Existing configured mappings are respected.
        if (
            semantic_type == "category"
            and normalized_name not in configured_mappings
            and column.get("unique_count", 0) > 0
        ):
            pass


# =========================================================
# MAIN PLANNING FUNCTION
# =========================================================

def build_execution_plan(
    profile: dict,
    config: dict,
) -> dict:
    """
    Generate a configuration-aware autonomous execution plan.

    The returned cleaning_plan is compatible with
    src.cleaning.clean_dataframe().

    This planner does not modify the input dataframe.
    It does not execute transformations.
    """

    if not isinstance(profile, dict):
        raise TypeError(
            "Profile must be a dictionary."
        )

    if not isinstance(config, dict):
        raise TypeError(
            "Configuration must be a dictionary."
        )

    if not profile.get("columns_profile"):
        raise ValueError(
            "Profile must contain columns_profile."
        )

    cleaning_config = _get_cleaning_config(config)

    warnings = _validate_configuration(
        cleaning_config
    )

    cleaning_plan = _build_cleaning_plan(
        profile,
        config,
    )

    decisions = []

    _analyze_configured_actions(
        cleaning_plan,
        decisions,
    )

    _analyze_profile(
        profile,
        cleaning_plan,
        decisions,
    )

    high_risk_count = sum(
        item["risk"] == "high"
        for item in decisions
    )

    medium_risk_count = sum(
        item["risk"] == "medium"
        for item in decisions
    )

    approval_count = sum(
        item["requires_approval"]
        for item in decisions
    )

    execution_plan = {
        "planner_version": PLANNER_VERSION,

        "summary": (
            "Configuration-aware autonomous data engineering plan."
        ),

        "cleaning_plan": cleaning_plan,

        "decisions": decisions,

        "risk_level": _overall_risk(decisions),

        "confidence": _overall_confidence(decisions),

        "requires_approval": approval_count > 0,

        "approval_required_count": approval_count,

        "high_risk_decisions": high_risk_count,

        "medium_risk_decisions": medium_risk_count,

        "total_decisions": len(decisions),

        "warnings": warnings,

        "execution_mode": (
            "review_required"
            if approval_count > 0
            else "automatic"
        ),
    }

    return execution_plan
