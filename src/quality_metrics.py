import pandas as pd

from .auto_clean import _category_mapping, _is_text, normalize_name, tidy_text, unique_names
from .value_parsing import NULL_TOKENS, parse_number_values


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


def derive_rules(cleaned_df, kinds, rules=None, meaningful_blanks=(), relationships=()):
    """Add checks learned from the data: types, categories and column formulas.

    None of them lists the cleaned values. A score that compared the cleaned
    file with itself would always be 100%.
    """
    rules = dict(rules or {})
    rules["expected_types"] = {
        c: k for c, k in kinds.items() if k in {"numeric", "date", "email"}
    }
    rules["label_columns"] = {
        c: k for c, k in kinds.items()
        if k in {"category", "gender", "country", "place"} and c in cleaned_df
    }
    rules["formulas"] = [
        {key: r[key] for key in ("result", "a", "b", "op")} for r in relationships or ()
    ]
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


def _rule_items(df, rules, name):
    items = rules.get(name) or {}
    pairs = items.items() if isinstance(items, dict) else ((c, None) for c in items)
    return [(normalize_name(c), v) for c, v in pairs if normalize_name(c) in df.columns]


def _count(df, absent, column, valid):
    present = ~absent[column]
    valid = pd.Series(valid, index=df.index).fillna(False).astype(bool)
    return column, int((valid & present).sum()), int(present.sum())


def _validity_checks(df, absent, rules):
    """Each check is (column, acceptable values, values checked)."""
    checks = []

    def check(column, valid):
        checks.append(_count(df, absent, column, valid))

    for column, _ in _rule_items(df, rules, "not_null_columns"):
        checks.append((column, int((~absent[column]).sum()), len(df)))
    for column, _ in _rule_items(df, rules, "unique_columns"):
        check(column, ~df[column].duplicated(keep=False))
    for column, bounds in _rule_items(df, rules, "numeric_ranges"):
        low, high = (bounds.get("min"), bounds.get("max")) if isinstance(bounds, dict) else bounds
        numeric = pd.to_numeric(df[column], errors="coerce")
        valid = numeric.notna()
        if low is not None:
            valid &= numeric >= low
        if high is not None:
            valid &= numeric <= high
        check(column, valid)
    for column, allowed in _rule_items(df, rules, "allowed_values"):
        check(column, df[column].isin(allowed))
    for column, pattern in _rule_items(df, rules, "regex_patterns"):
        check(column, df[column].astype("string").str.fullmatch(pattern, na=False))
    for column, kind in _rule_items(df, rules, "expected_types"):
        check(column, _matches_type(df[column], kind))
    return checks


def _one_spelling(series, kind):
    """True where a value has no stray spaces and no more common spelling.

    Judged only from the table being scored, whether or not it was cleaned.
    """
    text = series.astype(str)
    variants, typos = _category_mapping(series, kind, True)
    odd = set(variants) | set(typos) | {v for v in text.unique() if v != tidy_text(v)}
    return ~text.isin(odd)


def _as_numbers(series):
    if pd.api.types.is_numeric_dtype(series):
        return series.astype(float)
    text = series.dropna().astype(str)
    return text.map(parse_number_values(text.unique())).astype(float).reindex(series.index)


def _consistency_checks(df, absent, rules):
    """Each check is (column, consistent values, values checked)."""
    checks = []

    def check(column, valid):
        checks.append(_count(df, absent, column, valid))

    for column, mapping in _rule_items(df, rules, "category_mappings"):
        check(column, df[column].isin(set(mapping.values())))
    for column, _ in _rule_items(df, rules, "trimmed_text_columns"):
        text = df[column].astype("string")
        check(column, text.eq(text.str.strip()))
    for column, kind in _rule_items(df, rules, "label_columns"):
        if _is_text(df[column]):
            check(column, _one_spelling(df[column].mask(absent[column]), kind))

    numbers = {}
    for rule in rules.get("formulas") or ():
        columns = [normalize_name(rule[key]) for key in ("a", "b", "result")]
        if not set(columns) <= set(df.columns):
            continue
        for column in columns:
            if column not in numbers:
                numbers[column] = _as_numbers(df[column].mask(absent[column]))
        a, b, result = (numbers[column] for column in columns)
        expected = a * b if rule["op"] == "×" else a + b
        known = expected.notna() & result.notna()
        agrees = (expected - result).abs() <= (result.abs() * 1e-6).clip(lower=0.011)
        checks.append((columns[2], int((agrees & known).sum()), int(known.sum())))
    return checks


def calculate_quality_metrics(df, rules=None, distinct_rows=()):
    """
    Calculate dataset quality across multiple dimensions.

    rules may contain: not_null_columns, unique_columns, numeric_ranges,
    allowed_values, regex_patterns, category_mappings, trimmed_text_columns,
    expected_types, label_columns and formulas. Column names are matched after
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

    # 1. COMPLETENESS
    # A blank that means "does not apply" is not a gap.
    optional = {column for column, _ in _rule_items(df, rules, "meaningful_blanks")}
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
    checks = _validity_checks(df, absent, rules)
    possible = sum(n for _, _, n in checks)
    validity_assessed = possible > 0
    # Without rules, do not claim that the data has been validated.
    validity = _percentage(sum(v for _, v, _ in checks), possible) if possible else None

    # 4. CONSISTENCY: does the table agree with itself?
    checks = _consistency_checks(df, absent, rules)
    possible = sum(n for _, _, n in checks)
    consistency_assessed = possible > 0
    consistency = _percentage(sum(v for _, v, _ in checks), possible) if possible else None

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
    """One line per column, using the same rules as the overall score."""
    rules = rules or {}
    table = df.copy()
    table.columns = unique_names(df.columns)
    absent = missing_mask(table)

    def scores(checks):
        totals = {}
        for column, valid, possible in checks:
            good, seen = totals.get(column, (0, 0))
            totals[column] = good + valid, seen + possible
        return {c: _percentage(good, seen) for c, (good, seen) in totals.items() if seen}

    validity = scores(_validity_checks(table, absent, rules))
    consistency = scores(_consistency_checks(table, absent, rules))

    records = []
    for name, column in zip(df.columns, table.columns):
        series, total = table[column].mask(absent[column]), len(table)
        missing = int(absent[column].sum())
        unique_values = int(series.nunique(dropna=True))
        records.append({
            "Column": name,
            "Data Type": str(table[column].dtype),
            "Total Values": total,
            "Missing Values": missing,
            "Completeness (%)": _percentage(total - missing, total),
            "Unique Values": unique_values,
            "Uniqueness (%)": _percentage(unique_values, total - missing),
            "Validity (%)": validity.get(column),
            "Consistency (%)": consistency.get(column),
        })

    return pd.DataFrame(records).sort_values("Completeness (%)", ascending=True)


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
