
from __future__ import annotations

import re
import math
from typing import Any

import numpy as np
import pandas as pd


# =========================================================
# CONFIGURATION
# =========================================================

MAX_EXAMPLES = 5
MAX_CORRELATION_PAIRS = 20
MAX_PATTERN_SAMPLE = 5000

EMAIL_PATTERN = re.compile(
    r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$"
)

PHONE_PATTERN = re.compile(
    r"^\+?[\d\s().-]{7,20}$"
)

URL_PATTERN = re.compile(
    r"^https?://",
    re.IGNORECASE,
)

DATE_PATTERN = re.compile(
    r"^\d{1,4}[-/]\d{1,2}[-/]\d{1,4}$"
)


# =========================================================
# GENERAL HELPERS
# =========================================================

def _safe_float(value: Any):
    try:
        result = float(value)

        if math.isfinite(result):
            return round(result, 4)

        return None

    except (TypeError, ValueError, OverflowError):
        return None


def _normalize_name(name: Any) -> str:
    return re.sub(
        r"[^a-z0-9]+",
        "_",
        str(name).strip().lower()
    ).strip("_")


def _column_name_role(name: str) -> str:
    name = _normalize_name(name)

    if any(x in name for x in ["email", "e_mail"]):
        return "email"

    if any(x in name for x in ["phone", "mobile", "telephone"]):
        return "phone"

    if any(x in name for x in ["url", "website", "link"]):
        return "url"

    if any(x in name for x in [
        "date", "timestamp", "created_at",
        "updated_at", "time"
    ]):
        return "date"

    if any(x in name for x in [
        "price", "amount", "salary", "revenue",
        "cost", "payment", "total", "balance"
    ]):
        return "monetary"

    if any(x in name for x in [
        "percent", "percentage", "rate", "ratio"
    ]):
        return "percentage"

    if any(x in name for x in [
        "customer_id", "user_id", "employee_id",
        "product_id", "order_id", "record_id",
        "account_id"
    ]) or name == "id" or name.endswith("_id"):
        return "identifier"

    if any(x in name for x in [
        "first_name", "last_name", "full_name",
        "customer_name", "employee_name"
    ]):
        return "person_name"

    if any(x in name for x in [
        "city", "country", "state", "address",
        "location", "postal_code", "zip_code"
    ]):
        return "location"

    if any(x in name for x in [
        "status", "category", "type", "gender",
        "department", "segment"
    ]):
        return "category"

    return "unknown"


# =========================================================
# SEMANTIC TYPE DETECTION
# =========================================================

def _detect_semantic_type(series: pd.Series, name: str) -> str:
    """
    Infer the likely business meaning of a column.

    Uses column names, pandas dtypes and sampled values.
    This is a heuristic classification, not a guarantee.
    """

    name_role = _column_name_role(name)

    if name_role != "unknown":
        return name_role

    if pd.api.types.is_bool_dtype(series):
        return "boolean"

    if pd.api.types.is_datetime64_any_dtype(series):
        return "date"

    if pd.api.types.is_numeric_dtype(series):
        return "numeric"

    values = series.dropna()

    if values.empty:
        return "unknown"

    sample = values.astype(str).head(
        MAX_PATTERN_SAMPLE
    ).str.strip()

    if sample.empty:
        return "unknown"

    non_empty = sample[sample != ""]

    if non_empty.empty:
        return "unknown"

    email_ratio = non_empty.str.match(
        EMAIL_PATTERN
    ).mean()

    if email_ratio >= 0.8:
        return "email"

    url_ratio = non_empty.str.match(
        URL_PATTERN
    ).mean()

    if url_ratio >= 0.8:
        return "url"

    date_ratio = non_empty.str.match(
        DATE_PATTERN
    ).mean()

    if date_ratio >= 0.8:
        return "date"

    phone_ratio = non_empty.str.match(
        PHONE_PATTERN
    ).mean()

    if phone_ratio >= 0.8:
        return "phone"

    numeric_values = pd.to_numeric(
        non_empty.str.replace(",", "", regex=False),
        errors="coerce"
    )

    numeric_ratio = numeric_values.notna().mean()

    if numeric_ratio >= 0.9:
        return "numeric"

    unique_ratio = (
        non_empty.nunique() / max(len(non_empty), 1)
    )

    if unique_ratio >= 0.95:
        return "text_identifier"

    if unique_ratio <= 0.2:
        return "category"

    return "text"


# =========================================================
# PATTERN ANALYSIS
# =========================================================

def _detect_patterns(series: pd.Series, semantic_type: str):
    values = series.dropna().astype(str).str.strip()

    if values.empty:
        return []

    sample = values.head(MAX_PATTERN_SAMPLE)

    patterns = []

    if semantic_type == "email":
        invalid = int(
            (~sample.str.match(EMAIL_PATTERN)).sum()
        )

        if invalid:
            patterns.append({
                "type": "invalid_email_format",
                "count": invalid
            })

    elif semantic_type == "phone":
        invalid = int(
            (~sample.str.match(PHONE_PATTERN)).sum()
        )

        if invalid:
            patterns.append({
                "type": "potentially_invalid_phone_format",
                "count": invalid
            })

    elif semantic_type == "date":
        parsed = pd.to_datetime(
            sample,
            errors="coerce"
        )

        invalid = int(parsed.isna().sum())

        if invalid:
            patterns.append({
                "type": "unparseable_date_values",
                "count": invalid
            })

    elif semantic_type == "numeric":
        parsed = pd.to_numeric(
            sample.str.replace(",", "", regex=False),
            errors="coerce"
        )

        invalid = int(parsed.isna().sum())

        if invalid:
            patterns.append({
                "type": "non_numeric_values",
                "count": invalid
            })

    return patterns


# =========================================================
# NUMERIC STATISTICS
# =========================================================

def _numeric_statistics(series: pd.Series) -> dict:
    numeric = pd.to_numeric(
        series,
        errors="coerce"
    ).dropna()

    if numeric.empty:
        return {}

    return {
        "min": _safe_float(numeric.min()),
        "max": _safe_float(numeric.max()),
        "mean": _safe_float(numeric.mean()),
        "median": _safe_float(numeric.median()),
        "std": _safe_float(numeric.std()),
        "zero_count": int((numeric == 0).sum()),
        "negative_count": int((numeric < 0).sum()),
        "positive_count": int((numeric > 0).sum()),
        "outlier_count_iqr": _iqr_outlier_count(numeric),
    }


def _iqr_outlier_count(series: pd.Series) -> int:
    if len(series) < 4:
        return 0

    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)

    iqr = q3 - q1

    if iqr == 0:
        return 0

    lower = q1 - (1.5 * iqr)
    upper = q3 + (1.5 * iqr)

    return int(
        ((series < lower) | (series > upper)).sum()
    )


# =========================================================
# COLUMN QUALITY RISKS
# =========================================================

def _column_quality_risks(
    series: pd.Series,
    semantic_type: str,
    null_pct: float,
    unique_count: int,
) -> list[dict]:

    risks = []

    if null_pct >= 50:
        risks.append({
            "risk": "high_missing_values",
            "severity": "high",
            "message": (
                f"{null_pct}% of this column is missing."
            )
        })

    elif null_pct >= 20:
        risks.append({
            "risk": "moderate_missing_values",
            "severity": "medium",
            "message": (
                f"{null_pct}% of this column is missing."
            )
        })

    if series.nunique(dropna=False) <= 1 and len(series) > 1:
        risks.append({
            "risk": "constant_column",
            "severity": "medium",
            "message": (
                "This column contains only one distinct value."
            )
        })

    if semantic_type == "identifier":
        if unique_count < len(series.dropna()):
            risks.append({
                "risk": "duplicate_identifiers",
                "severity": "medium",
                "message": (
                    "This identifier column contains repeated values."
                )
            })

    if semantic_type == "email":
        sample = series.dropna().astype(str)

        invalid_count = int(
            (~sample.str.match(EMAIL_PATTERN)).sum()
        )

        if invalid_count:
            risks.append({
                "risk": "invalid_email_values",
                "severity": "high",
                "message": (
                    f"{invalid_count} values do not match "
                    "the expected email format."
                )
            })

    return risks


# =========================================================
# COLUMN PROFILE
# =========================================================

def _profile_column(name: Any, series: pd.Series) -> dict:

    null_count = int(series.isna().sum())

    null_pct = (
        round(float(series.isna().mean() * 100), 2)
        if len(series)
        else 0.0
    )

    unique_count = int(
        series.nunique(dropna=True)
    )

    semantic_type = _detect_semantic_type(
        series,
        str(name)
    )

    examples = (
        series.dropna()
        .astype(str)
        .head(MAX_EXAMPLES)
        .tolist()
    )

    statistics = {}

    if semantic_type in ["numeric", "monetary", "percentage"]:
        statistics = _numeric_statistics(series)

    patterns = _detect_patterns(
        series,
        semantic_type
    )

    risks = _column_quality_risks(
        series,
        semantic_type,
        null_pct,
        unique_count
    )

    return {
        "name": str(name),
        "dtype": str(series.dtype),

        # Existing compatibility fields
        "null_count": null_count,
        "null_pct": null_pct,
        "unique_count": unique_count,
        "examples": examples,

        # New intelligence fields
        "semantic_type": semantic_type,
        "statistics": statistics,
        "patterns": patterns,
        "quality_risks": risks,
        "is_potential_identifier": (
            semantic_type in [
                "identifier",
                "text_identifier"
            ]
        ),
    }


# =========================================================
# RELATIONSHIP DISCOVERY
# =========================================================

def _discover_relationships(df: pd.DataFrame) -> dict:

    numeric_df = df.select_dtypes(
        include=[np.number]
    )

    correlations = []

    if numeric_df.shape[1] >= 2:
        corr_matrix = numeric_df.corr(
            method="pearson"
        )

        for i, col_a in enumerate(corr_matrix.columns):
            for col_b in corr_matrix.columns[i + 1:]:

                correlation = corr_matrix.loc[
                    col_a,
                    col_b
                ]

                if pd.isna(correlation):
                    continue

                correlations.append({
                    "column_a": str(col_a),
                    "column_b": str(col_b),
                    "correlation": round(
                        float(correlation),
                        4
                    ),
                    "strength": (
                        "strong"
                        if abs(correlation) >= 0.7
                        else "moderate"
                        if abs(correlation) >= 0.4
                        else "weak"
                    )
                })

    correlations.sort(
        key=lambda item: abs(item["correlation"]),
        reverse=True
    )

    return {
        "numeric_correlations": correlations[
            :MAX_CORRELATION_PAIRS
        ]
    }


# =========================================================
# DATA QUALITY SUMMARY
# =========================================================

def _build_quality_summary(
    df: pd.DataFrame,
    columns_profile: list[dict]
) -> dict:

    total_cells = int(
        df.shape[0] * df.shape[1]
    )

    missing_cells = int(
        df.isna().sum().sum()
    )

    missing_pct = (
        round(missing_cells / total_cells * 100, 2)
        if total_cells
        else 0.0
    )

    high_risk_columns = [
        column["name"]
        for column in columns_profile
        if any(
            risk["severity"] == "high"
            for risk in column["quality_risks"]
        )
    ]

    medium_risk_columns = [
        column["name"]
        for column in columns_profile
        if any(
            risk["severity"] == "medium"
            for risk in column["quality_risks"]
        )
    ]

    return {
        "total_cells": total_cells,
        "missing_cells": missing_cells,
        "missing_percentage": missing_pct,
        "high_risk_columns": high_risk_columns,
        "medium_risk_columns": medium_risk_columns,
        "high_risk_column_count": len(high_risk_columns),
        "medium_risk_column_count": len(medium_risk_columns),
    }


# =========================================================
# CLEANING RECOMMENDATIONS
# =========================================================

def _generate_recommendations(
    df: pd.DataFrame,
    columns_profile: list[dict],
) -> list[dict]:

    recommendations = []

    for column in columns_profile:

        name = column["name"]
        semantic_type = column["semantic_type"]
        risks = column["quality_risks"]

        for risk in risks:

            risk_type = risk["risk"]

            if risk_type in [
                "high_missing_values",
                "moderate_missing_values"
            ]:
                recommendations.append({
                    "column": name,
                    "action": "review_missing_values",
                    "priority": risk["severity"],
                    "reason": risk["message"],
                    "requires_approval": True,
                })

            elif risk_type == "invalid_email_values":
                recommendations.append({
                    "column": name,
                    "action": "review_email_formats",
                    "priority": "high",
                    "reason": risk["message"],
                    "requires_approval": True,
                })

            elif risk_type == "duplicate_identifiers":
                recommendations.append({
                    "column": name,
                    "action": "investigate_duplicate_identifiers",
                    "priority": "medium",
                    "reason": risk["message"],
                    "requires_approval": True,
                })

            elif risk_type == "constant_column":
                recommendations.append({
                    "column": name,
                    "action": "review_constant_column",
                    "priority": "medium",
                    "reason": risk["message"],
                    "requires_approval": True,
                })

        if semantic_type == "date" and column["patterns"]:
            recommendations.append({
                "column": name,
                "action": "review_date_parsing",
                "priority": "medium",
                "reason": (
                    "Some values may not follow a consistent "
                    "date format."
                ),
                "requires_approval": True,
            })

    if df.duplicated().any():
        recommendations.append({
            "column": None,
            "action": "review_exact_duplicates",
            "priority": "medium",
            "reason": (
                f"{int(df.duplicated().sum())} exact duplicate "
                "rows were detected."
            ),
            "requires_approval": True,
        })

    return recommendations


# =========================================================
# MAIN DATA UNDERSTANDING ENGINE
# =========================================================

def profile_dataframe(df: pd.DataFrame) -> dict:
    """
    Generate a structured intelligence profile for a dataset.

    Existing profile keys are preserved for compatibility
    with the current LangGraph workflow.
    """

    if df is None:
        raise ValueError(
            "Input dataframe cannot be None."
        )

    if not isinstance(df, pd.DataFrame):
        raise TypeError(
            "Input must be a pandas DataFrame."
        )

    if df.empty:
        raise ValueError(
            "Input dataframe cannot be empty."
        )

    if len(df.columns) == 0:
        raise ValueError(
            "Input dataframe must contain at least one column."
        )

    columns_profile = []

    for name in df.columns:
        column_result = _profile_column(
            name,
            df[name]
        )

        columns_profile.append(
            column_result
        )

    quality_summary = _build_quality_summary(
        df,
        columns_profile
    )

    relationships = _discover_relationships(df)

    recommendations = _generate_recommendations(
        df,
        columns_profile
    )

    semantic_summary = {}

    for column in columns_profile:
        semantic_type = column["semantic_type"]

        semantic_summary[semantic_type] = (
            semantic_summary.get(semantic_type, 0) + 1
        )

    return {
        # Existing compatibility fields
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "exact_duplicate_rows": int(
            df.duplicated().sum()
        ),
        "columns_profile": columns_profile,

        # New intelligence fields
        "data_quality_summary": quality_summary,
        "semantic_summary": semantic_summary,
        "relationships": relationships,
        "cleaning_recommendations": recommendations,

        "intelligence_version": "1.0",
    }
