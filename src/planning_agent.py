
from __future__ import annotations

from typing import Any
import re


# =========================================================
# PLANNER CONFIGURATION
# =========================================================

PLANNER_VERSION = "2.0"

SUPPORTED_CLEANING_KEYS = {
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

SUPPORTED_MISSING_STRATEGIES = {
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


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)

        if result != result:
            return default

        return result
    except (TypeError, ValueError):
        return default


def _safe_list(value: Any) -> list:
    return value if isinstance(value, list) else []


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
    evidence: dict | None = None,
):
    risk = str(risk).lower()

    if risk not in {"low", "medium", "high"}:
        risk = "medium"

    confidence = max(
        0.0,
        min(1.0, _safe_float(confidence))
    )

    # Avoid duplicate recommendations for the same issue.
    decision_key = (
        action,
        _normalize_name(column or "")
    )

    for existing in decisions:
        existing_key = (
            existing["action"],
            _normalize_name(existing.get("column") or "")
        )

        if existing_key == decision_key:
            return

    decisions.append({
        "action": action,
        "column": column,
        "reason": reason,
        "risk": risk,
        "confidence": round(confidence, 2),
        "requires_approval": bool(requires_approval),
        "status": status,
        "evidence": evidence or {},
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

def _validate_configuration(
    cleaning: dict,
    columns: list[dict],
) -> list[str]:

    warnings = []

    available_columns = {
        _normalize_name(column.get("name", ""))
        for column in columns
    }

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

    if default_strategy not in SUPPORTED_MISSING_STRATEGIES:
        warnings.append(
            f"Unsupported default missing strategy: "
            f"{default_strategy!r}."
        )

    missing_strategies = cleaning.get(
        "missing_strategies",
        {}
    )

    if not isinstance(missing_strategies, dict):
        warnings.append(
            "missing_strategies must be a dictionary."
        )
        missing_strategies = {}

    for column, specification in missing_strategies.items():
        strategy = (
            specification.get("strategy", "preserve")
            if isinstance(specification, dict)
            else specification
        )

        if strategy not in SUPPORTED_MISSING_STRATEGIES:
            warnings.append(
                f"Unsupported missing strategy "
                f"{strategy!r} for column {column!r}."
            )

        if _normalize_name(column) not in available_columns:
            warnings.append(
                f"Configured missing-value column "
                f"{column!r} was not found in the dataset."
            )

    column_settings = (
        "numeric_columns",
        "date_columns",
        "parse_dates",
    )

    for setting in column_settings:
        configured = cleaning.get(setting, [])

        if not isinstance(configured, list):
            warnings.append(
                f"{setting} must be a list of column names."
            )
            continue

        for column_name in configured:
            if _normalize_name(column_name) not in available_columns:
                warnings.append(
                    f"Configured column {column_name!r} "
                    f"in {setting} was not found in the dataset."
                )

    for setting in (
        "category_mappings",
        "boolean_mappings",
        "numeric_ranges",
    ):
        configured = cleaning.get(setting, {})

        if not isinstance(configured, dict):
            warnings.append(
                f"{setting} must be a dictionary."
            )
            continue

        for column_name in configured:
            if _normalize_name(column_name) not in available_columns:
                warnings.append(
                    f"Configured column {column_name!r} "
                    f"in {setting} was not found in the dataset."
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

    plan = {
        key: value
        for key, value in cleaning.items()
        if key in SUPPORTED_CLEANING_KEYS
    }

    # Conservative defaults.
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
            "Normalize column names using a consistent naming convention.",
            "low",
            0.99,
            False,
            status="approved_by_configuration",
        )

    if plan.get("normalize_text"):
        _add_decision(
            decisions,
            "normalize_text",
            "Normalize text formatting and whitespace.",
            "low",
            0.98,
            False,
            status="approved_by_configuration",
        )

    if plan.get("standardize_missing_values"):
        _add_decision(
            decisions,
            "standardize_missing_values",
            "Convert configured missing-value tokens into null values.",
            "low",
            0.98,
            False,
            status="approved_by_configuration",
        )

    if plan.get("numeric_columns"):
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
            "Remove exact duplicate records. Review the affected rows "
            "before accepting this potentially destructive operation.",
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
            "Apply configured missing-value strategies. "
            "Review the impact on the original data.",
            "high",
            0.95,
            True,
            status="configured_requires_review",
        )

    if plan.get("numeric_ranges"):
        _add_decision(
            decisions,
            "clip_numeric_ranges",
            "Apply configured numeric range limits. "
            "Review values that would be changed.",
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
# DATASET INTELLIGENCE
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

        if not name:
            continue

        semantic_type = str(
            column.get("semantic_type", "unknown")
        ).lower()

        dtype = str(column.get("dtype", "")).lower()

        unique_count = int(
            _safe_float(column.get("unique_count", 0))
        )

        null_count = int(
            _safe_float(column.get("null_count", 0))
        )

        null_pct = _safe_float(
            column.get("null_pct", 0)
        )

        row_count = int(
            _safe_float(profile.get("rows", 0))
        )

        risks = _safe_list(
            column.get("quality_risks", [])
        )

        patterns = _safe_list(
            column.get("patterns", [])
        )

        normalized_name = _normalize_name(name)

        # -------------------------------------------------
        # Numeric conversion candidates
        # -------------------------------------------------

        numeric_types = {
            "numeric",
            "monetary",
            "percentage",
        }

        already_numeric = any(
            dtype.startswith(prefix)
            for prefix in ("int", "float", "uint")
        )

        if (
            semantic_type in numeric_types
            and normalized_name not in configured_numeric
            and not already_numeric
        ):
            _add_decision(
                decisions,
                "infer_numeric_conversion",
                "Profiling suggests this column may contain numeric "
                "values. Inspect its samples and invalid values "
                "before converting it.",
                "medium",
                0.80,
                True,
                column=name,
                evidence={
                    "semantic_type": semantic_type,
                    "dtype": dtype,
                    "examples": _safe_list(
                        column.get("examples", [])
                    )[:5],
                },
            )

        # -------------------------------------------------
        # Date conversion candidates
        # -------------------------------------------------

        if (
            semantic_type == "date"
            and normalized_name not in configured_dates
            and "datetime" not in dtype
        ):
            _add_decision(
                decisions,
                "infer_date_conversion",
                "Profiling suggests this column may contain dates. "
                "Confirm the date format and interpretation "
                "before conversion.",
                "medium",
                0.80,
                True,
                column=name,
                evidence={
                    "semantic_type": semantic_type,
                    "dtype": dtype,
                    "examples": _safe_list(
                        column.get("examples", [])
                    )[:5],
                },
            )

        # -------------------------------------------------
        # Missing-value analysis
        # -------------------------------------------------

        if null_pct > 0:
            risk = "high" if null_pct >= 30 else "medium"

            _add_decision(
                decisions,
                "review_missing_values",
                f"This column contains missing values "
                f"({null_pct:.2f}%). Determine whether to preserve, "
                f"impute, or remove affected records.",
                risk,
                0.99,
                True,
                column=name,
                evidence={
                    "null_count": null_count,
                    "null_pct": round(null_pct, 2),
                    "row_count": row_count,
                },
            )

        # -------------------------------------------------
        # Identifier and uniqueness analysis
        # -------------------------------------------------

        if (
            semantic_type == "identifier"
            and row_count > 0
            and unique_count < row_count
        ):
            _add_decision(
                decisions,
                "investigate_duplicate_identifiers",
                "This column appears to contain identifiers, "
                "but its values are not unique. Check whether "
                "duplicates are valid in this dataset.",
                "medium",
                0.85,
                True,
                column=name,
                evidence={
                    "unique_count": unique_count,
                    "row_count": row_count,
                },
            )

        # -------------------------------------------------
        # Constant columns
        # -------------------------------------------------

        if (
            row_count > 0
            and unique_count == 1
        ):
            _add_decision(
                decisions,
                "review_constant_column",
                "This column contains only one distinct non-null "
                "value. Determine whether it is useful metadata "
                "or an unnecessary column.",
                "medium",
                0.99,
                True,
                column=name,
                evidence={
                    "unique_count": unique_count,
                    "examples": _safe_list(
                        column.get("examples", [])
                    )[:3],
                },
            )

        # -------------------------------------------------
        # Quality risks from the profiler
        # -------------------------------------------------

        for risk in risks:
            if not isinstance(risk, dict):
                continue

            risk_name = str(
                risk.get("risk", "unknown")
            )

            severity = str(
                risk.get("severity", "medium")
            ).lower()

            if severity not in {"low", "medium", "high"}:
                severity = "medium"

            reason = str(
                risk.get(
                    "message",
                    "A data quality risk was detected."
                )
            )

            _add_decision(
                decisions,
                "review_data_quality_risk",
                f"{risk_name}: {reason}",
                severity,
                0.90,
                True,
                column=name,
                evidence={
                    "risk_type": risk_name,
                    "profiler_severity": severity,
                },
            )

        # -------------------------------------------------
        # Detected patterns
        # -------------------------------------------------

        for pattern in patterns:
            if not isinstance(pattern, dict):
                continue

            pattern_type = str(
                pattern.get("type", "unknown")
            )

            _add_decision(
                decisions,
                "review_detected_pattern",
                f"Profiling detected the pattern "
                f"{pattern_type!r}. Verify whether it indicates "
                f"a formatting inconsistency or valid data.",
                "medium",
                0.85,
                True,
                column=name,
                evidence={
                    "pattern_type": pattern_type,
                },
            )

        # -------------------------------------------------
        # Category analysis
        # -------------------------------------------------

        if (
            semantic_type == "category"
            and normalized_name not in configured_mappings
            and unique_count > 0
        ):
            _add_decision(
                decisions,
                "review_category_consistency",
                "This column appears categorical. Review its "
                "distinct values for inconsistent spelling, "
                "capitalization, or category representation. "
                "No category mapping will be invented.",
                "low",
                0.80,
                False,
                column=name,
                evidence={
                    "unique_count": unique_count,
                    "examples": _safe_list(
                        column.get("examples", [])
                    )[:5],
                },
            )


# =========================================================
# OPTIONAL BUSINESS CONTEXT
# =========================================================

def _analyze_business_context(
    config: dict,
    decisions: list[dict],
) -> dict:

    context = config.get("business_context", {})

    if not isinstance(context, dict):
        context = {}

    domain = context.get(
        "domain",
        config.get("domain")
    )

    description = context.get(
        "description",
        ""
    )

    business_rules = context.get(
        "business_rules",
        config.get("business_rules", [])
    )

    if not isinstance(business_rules, list):
        business_rules = []

    if domain or description or business_rules:
        _add_decision(
            decisions,
            "consider_business_context",
            "Optional business context was supplied. "
            "Use its rules to guide human review and future "
            "planning; do not assume unspecified business rules.",
            "low",
            1.0,
            False,
            status="context_available",
            evidence={
                "domain": domain,
                "description": description,
                "business_rule_count": len(business_rules),
            },
        )

    return {
        "domain": domain,
        "description": description,
        "business_rules": business_rules,
    }


# =========================================================
# MAIN PLANNING FUNCTION
# =========================================================

def build_execution_plan(
    profile: dict,
    config: dict,
) -> dict:
    """
    Build a domain-independent, evidence-based execution plan.

    The planner:
    - Uses the dataset profile and configured cleaning options.
    - Supports optional business context.
    - Reports schema and configuration mismatches.
    - Makes evidence-based recommendations.
    - Flags risky transformations for approval.
    - Does not modify the input dataframe.
    - Does not execute transformations.

    The cleaning_plan remains compatible with
    src.cleaning.clean_dataframe().
    """

    if not isinstance(profile, dict):
        raise TypeError(
            "Profile must be a dictionary."
        )

    if not isinstance(config, dict):
        raise TypeError(
            "Configuration must be a dictionary."
        )

    columns = _get_column_profile(profile)

    if not columns:
        raise ValueError(
            "Profile must contain columns_profile."
        )

    cleaning_config = _get_cleaning_config(config)

    warnings = _validate_configuration(
        cleaning_config,
        columns,
    )

    cleaning_plan = _build_cleaning_plan(
        profile,
        config,
    )

    decisions = []

    # Analyze explicitly configured operations.
    _analyze_configured_actions(
        cleaning_plan,
        decisions,
    )

    # Analyze the actual dataset profile.
    _analyze_profile(
        profile,
        cleaning_plan,
        decisions,
    )

    # Incorporate optional user-supplied context.
    business_context = _analyze_business_context(
        config,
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

    dataset_summary = {
        "rows": int(
            _safe_float(profile.get("rows", 0))
        ),
        "columns": len(columns),
        "duplicate_rows": int(
            _safe_float(
                profile.get("exact_duplicate_rows", 0)
            )
        ),
        "semantic_types_detected": sorted({
            str(column.get("semantic_type", "unknown"))
            for column in columns
        }),
    }

    execution_plan = {
        "planner_version": PLANNER_VERSION,

        "summary": (
            "Domain-independent adaptive data engineering plan "
            "built from dataset profiling, configuration, and "
            "optional business context."
        ),

        "cleaning_plan": cleaning_plan,

        "dataset_summary": dataset_summary,

        "business_context": business_context,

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
