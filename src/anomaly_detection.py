"""Find values a person should look at, in any dataset."""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from .value_parsing import cannot_be_negative, name_role, name_tokens


EMAIL = r"[^@\s]+@[^@\s]+\.[A-Za-z]{2,}"
MAY_BE_FUTURE = {
    "due", "expiry", "expiration", "expires", "end", "deadline", "delivery",
    "renewal", "valid", "until", "next", "planned", "scheduled", "target",
    "maturity", "event", "departure", "arrival", "checkout", "checkin",
}
CAFE = ("quantity", "price_per_unit", "total_spent")


def _outliers(values: pd.Series) -> pd.Series:
    """Values far outside the normal range (three times the middle spread)."""
    none = pd.Series(False, index=values.index)
    valid = values.dropna()
    if len(valid) < 5 or valid.nunique() < 5:
        return none

    # Money and counts are often lopsided; a log scale stops ordinary large
    # values from being reported as mistakes.
    if valid.min() > 0 and valid.skew() > 1:
        values, valid = np.log(values), np.log(valid)

    q1, q3 = valid.quantile(0.25), valid.quantile(0.75)
    spread = q3 - q1
    if spread == 0:
        return none
    found = ((values < q1 - 3 * spread) | (values > q3 + 3 * spread)).fillna(False)

    # When many values are "extreme", that is the shape of the data.
    return found if found.sum() <= max(3, 0.02 * len(valid)) else none


def detect_anomalies(df, kinds=None, relationships=None, ranges=None):
    """
    kinds: optional {column: kind} from the cleaning engine.
    relationships: optional arithmetic rules found between columns.
    ranges: optional {column: {"min": x, "max": y}} of plausible values.
    """
    kinds, ranges = kinds or {}, ranges or {}
    results = []

    def report(mask, column, reason, severity):
        mask = pd.Series(mask, index=df.index).fillna(False).astype(bool)
        for row, value in df.loc[mask, column].items():
            if isinstance(value, (int, float, np.number)) and not isinstance(value, bool):
                value = float(value)
            elif isinstance(value, pd.Timestamp):
                value = value.strftime("%Y-%m-%d")
            results.append({
                "row": int(row), "column": column,
                "value": value if isinstance(value, float) else str(value),
                "reason": reason, "severity": severity,
            })

    rules = [
        (r["a"], r["b"], r["result"], r["op"]) for r in relationships or []
        if {r["a"], r["b"], r["result"]} <= set(df.columns)
    ]
    if set(CAFE) <= set(df.columns):
        rules = [r for r in rules if set(r[:3]) != set(CAFE)]
        rules.append((*CAFE, "×"))

    explained = {}
    for a, b, c, op in rules:
        x, y, z = (pd.to_numeric(df[k], errors="coerce").astype(float) for k in (a, b, c))
        expected = x * y if op == "×" else x + y
        known = expected.notna() & z.notna()
        wrong = known & ((expected - z).abs() > np.maximum(0.011, z.abs() * 1e-6))
        reason = (
            "Quantity and price calculation mismatch" if (a, b, c) == CAFE
            else f"Does not equal {a} {op} {b}"
        )
        report(wrong, c, reason, "High")
        for k in (a, b, c):
            explained[k] = explained.get(k, False) | (known & ~wrong)

    for column in df.columns:
        series = df[column]
        kind = kinds.get(column)
        role = name_role(column)

        if pd.api.types.is_datetime64_any_dtype(series):
            if not set(name_tokens(column)) & MAY_BE_FUTURE:
                report(series > pd.Timestamp(datetime.now() + timedelta(days=1)),
                       column, "Date is in the future", "Medium")
            continue

        if kind == "identifier" or (kind is None and role == "identifier"):
            present = series.dropna()
            # Only a column that is almost always unique is meant to be unique.
            if len(present) >= 5 and 0.95 <= present.nunique() / len(present) < 1:
                report(series.notna() & series.duplicated(), column,
                       "Identifier is used more than once", "High")
            continue

        if kind == "email" or (kind is None and role == "email"):
            report(series.notna() & ~series.astype(str).str.fullmatch(EMAIL),
                   column, "Not a valid email address", "Medium")
            continue

        if pd.api.types.is_bool_dtype(series):
            continue
        if not pd.api.types.is_numeric_dtype(series) and column not in CAFE:
            continue

        values = pd.to_numeric(series, errors="coerce").astype(float)
        negative = (values < 0) & cannot_be_negative(column)
        report(negative, column, "Negative value detected", "High")

        limits = ranges.get(column) or {}
        low, high = limits.get("min"), limits.get("max")
        outside = pd.Series(False, index=df.index)
        if low is not None:
            outside |= values < low
        if high is not None:
            outside |= values > high
        outside &= ~negative
        # A "limit" that many values break is a wrong limit, not many errors.
        if outside.sum() > max(3, 0.02 * values.notna().sum()):
            outside[:] = False
        report(outside, column, "Outside the plausible range", "High")

        far = _outliers(values) & ~negative & ~outside
        # A large total that equals price x quantity is a large sale, not an error.
        if column in explained:
            far &= ~explained[column]
        report(far, column, "Statistical outlier detected", "Medium")

    return {"total_anomalies": len(results), "anomalies": results}
