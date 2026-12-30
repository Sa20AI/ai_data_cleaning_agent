import pandas as pd

from .auto_clean import normalize_name, unique_names
from .value_parsing import NULL_TOKENS


def _percentage(valid, total):
    if total == 0:
        return 100.0
    return round((valid / total) * 100, 2)


def missing_mask(df):
    """True where no real value exists, including text such as ERROR or Unknown.

    Counting that text as data would let a file score 100% by being filled
    with placeholders.
    """
    mask = df.isna()
    for position, column in enumerate(df.columns):
        series = df.iloc[:, position]
        if series.dtype == object or pd.api.types.is_string_dtype(series):
            hidden = {
                v for v in series.dropna().unique()
                if isinstance(v, str) and v.strip().casefold() in NULL_TOKENS
            }
            if hidden:
                mask.iloc[:, position] = mask.iloc[:, position] | series.isin(hidden)
    return mask


def derive_rules(cleaned_df, kinds, rules=None, meaningful_blanks=()):
    """Add checks learned from the data: types to match, and agreed spellings."""
    rules = dict(rules or {})
    rules["expected_types"] = {
        c: k for c, k in kinds.items() if k in {"numeric", "date", "email"}
    }
    rules["canonical_values"] = {
        c: cleaned_df[c].dropna().astype(str).unique().tolist()
        for c, k in kinds.items()
        if k in {"category", "gender", "country", "place"} and c in cleaned_df
    }
    rules["meaningful_blanks"] = list(meaningful_blanks)
    return rules


def _matches_type(series, kind):
    if kind == "numeric":
        return pd.to_numeric(series, errors="coerce").notna()
    if kind == "email":
        return series.astype(str).str.fullmatch(r"[^@\s]+@[^@\s]+\.[A-Za-z]{2,}")
    if pd.api.types.is_datetime64_any_dtype(series):
        return series.notna()
    text = series.astype(str)
    iso = text.str.match(r"^\d{4}-\d{2}-\d{2}")
    return iso & pd.to_datetime(text.str[:10], errors="coerce", format="%Y-%m-%d").notna()


def calculate_quality_metrics(df, rules=None, distinct_rows=()):
    """
    Calculate dataset quality across multiple dimensions.

    rules may contain: not_null_columns, unique_columns, numeric_ranges,
    allowed_values, regex_patterns, category_mappings, trimmed_text_columns,
    expected_types and canonical_values. Column names are matched after
    standardising, so the same rules work before and after cleaning.

    distinct_rows: positions known to be separate records, even if filling
    gaps made them look alike.
    """

    rules = rules or {}
    total_cells = df.size
    total_rows = len(df)

    if total_cells == 0:
        return {
            "quality_score": 0,
            "completeness": 0,
            "uniqueness": 0,
            "validity": 0,
            "consistency": 0,
            "accuracy": None,
            "missing_cells": 0,
            "duplicate_rows": 0,
            "validity_assessed": False,
            "consistency_assessed": False,
            "accuracy_assessed": False
        }

    df = df.copy()
    df.columns = unique_names(df.columns)
    absent = missing_mask(df)

    def rule_items(name):
        items = rules.get(name) or {}
        pairs = items.items() if isinstance(items, dict) else ((c, None) for c in items)
        return [(normalize_name(c), v) for c, v in pairs if normalize_name(c) in df.columns]

    # 1. COMPLETENESS
    # A blank that means "does not apply" is not a gap.
    optional = {column for column, _ in rule_items("meaningful_blanks")}
    needed = absent[[c for c in df.columns if c not in optional]]
    missing_cells = int(needed.sum().sum())
    completeness = _percentage(needed.size - missing_cells, needed.size)

    # 2. UNIQUENESS
    repeated = df.duplicated()
    if len(distinct_rows):
        repeated.iloc[list(distinct_rows)] = False
    duplicate_rows = int(repeated.sum())
    uniqueness = _percentage(total_rows - duplicate_rows, total_rows)

    # 3. VALIDITY: of the values present, how many are acceptable?
    # Blanks are already counted under completeness.
    checks = []

    def check(column, valid):
        present = ~absent[column]
        valid = pd.Series(valid, index=df.index).fillna(False).astype(bool)
        checks.append((int((valid & present).sum()), int(present.sum())))

    for column, _ in rule_items("not_null_columns"):
        checks.append((int((~absent[column]).sum()), total_rows))
    for column, _ in rule_items("unique_columns"):
        check(column, ~df[column].duplicated(keep=False))
    for column, bounds in rule_items("numeric_ranges"):
        low, high = (bounds.get("min"), bounds.get("max")) if isinstance(bounds, dict) else bounds
        numeric = pd.to_numeric(df[column], errors="coerce")
        valid = numeric.notna()
        if low is not None:
            valid &= numeric >= low
        if high is not None:
            valid &= numeric <= high
        check(column, valid)
    for column, allowed in rule_items("allowed_values"):
        check(column, df[column].isin(allowed))
    for column, pattern in rule_items("regex_patterns"):
        check(column, df[column].astype("string").str.fullmatch(pattern, na=False))
    for column, kind in rule_items("expected_types"):
        check(column, _matches_type(df[column], kind))

    possible = sum(n for _, n in checks)
    validity_assessed = possible > 0
    # Without rules, do not claim that the data has been validated.
    validity = _percentage(sum(v for v, _ in checks), possible) if possible else None

    # 4. CONSISTENCY: does each value use its agreed spelling?
    checks = []
    for column, mapping in rule_items("category_mappings"):
        check(column, df[column].isin(set(mapping.values())))
    for column, _ in rule_items("trimmed_text_columns"):
        text = df[column].astype("string")
        check(column, text.eq(text.str.strip()))
    for column, values in rule_items("canonical_values"):
        check(column, df[column].astype(str).isin(set(values)))

    possible = sum(n for _, n in checks)
    consistency_assessed = possible > 0
    consistency = _percentage(sum(v for v, _ in checks), possible) if possible else None

    # ------------------------------------------
    # 5. ACCURACY
    # ------------------------------------------

    # Accuracy requires trusted reference data.
    # It cannot be established from a dataset alone.
    accuracy = None
    accuracy_assessed = False

    # ------------------------------------------
    # 6. OVERALL QUALITY SCORE
    # ------------------------------------------

    # Only assessed dimensions contribute.
    dimensions = [
        (completeness, 0.30),
        (uniqueness, 0.20),
        (validity, 0.30),
        (consistency, 0.20)
    ]

    assessed = [
        (score, weight)
        for score, weight in dimensions
        if score is not None
    ]

    total_weight = sum(
        weight for _, weight in assessed
    )

    quality_score = (
        sum(
            score * weight
            for score, weight in assessed
        ) / total_weight
        if total_weight else 0
    )

    return {
        "quality_score": round(quality_score, 2),
        "completeness": completeness,
        "uniqueness": uniqueness,
        "validity": validity,
        "consistency": consistency,
        "accuracy": accuracy,
        "missing_cells": missing_cells,
        "duplicate_rows": duplicate_rows,
        "validity_assessed": validity_assessed,
        "consistency_assessed": consistency_assessed,
        "accuracy_assessed": accuracy_assessed
    }


# =====================================================
# COLUMN LEVEL QUALITY REPORT
# =====================================================

def column_quality_report(df, rules=None):

    rules = rules or {}

    records = []

    for column in df.columns:

        series = df[column]

        total = len(series)

        missing = int(series.isna().sum())

        completeness = _percentage(
            total - missing,
            total
        )

        unique_values = int(
            series.nunique(dropna=True)
        )

        uniqueness = _percentage(
            unique_values,
            total - missing
        ) if total > missing else 100.0

        # Rule-based validity
        validity_scores = []

        if column in rules.get(
            "numeric_ranges", {}
        ):

            minimum, maximum = rules[
                "numeric_ranges"
            ][column]

            numeric = pd.to_numeric(
                series,
                errors="coerce"
            )

            present = numeric.notna()

            valid = (
                present
                & (numeric >= minimum)
                & (numeric <= maximum)
            )

            if present.sum():
                validity_scores.append(
                    _percentage(
                        int(valid.sum()),
                        int(present.sum())
                    )
                )

        if column in rules.get(
            "allowed_values", {}
        ):

            present = series.notna()

            valid = series.isin(
                rules["allowed_values"][column]
            )

            if present.sum():
                validity_scores.append(
                    _percentage(
                        int((valid & present).sum()),
                        int(present.sum())
                    )
                )

        if validity_scores:
            validity = round(
                sum(validity_scores) / len(validity_scores),
                2
            )
        else:
            validity = None

        records.append({
            "Column": column,
            "Data Type": str(series.dtype),
            "Total Values": total,
            "Missing Values": missing,
            "Completeness (%)": completeness,
            "Unique Values": unique_values,
            "Uniqueness (%)": uniqueness,
            "Validity (%)": validity
        })

    return pd.DataFrame(records).sort_values(
        "Completeness (%)",
        ascending=True
    )


# =====================================================
# MISSING VALUE REPORT
# =====================================================

def missing_value_report(df):

    report = pd.DataFrame({
        "Column": df.columns,
        "Missing Values": missing_mask(df).sum().values,
        "Missing Percentage": (
            missing_mask(df).mean().values * 100
        ).round(2)
    })

    return report.sort_values(
        "Missing Percentage",
        ascending=False
    )
