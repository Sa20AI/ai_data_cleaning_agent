from __future__ import annotations
import re
import pandas as pd


def _normalize_name(name: object) -> str:
    value = re.sub(r"[^a-zA-Z0-9]+", "_", str(name).strip().lower()).strip("_")
    return value or "unnamed_column"


def apply_cleaning_plan(df: pd.DataFrame, plan: dict) -> pd.DataFrame:
    out = df.copy(deep=True)

    if plan.get("normalize_column_names", True):
        names = [_normalize_name(c) for c in out.columns]
        # Ensure normalized names remain unique.
        seen, unique = {}, []
        for name in names:
            seen[name] = seen.get(name, 0) + 1
            unique.append(name if seen[name] == 1 else f"{name}_{seen[name]}")
        out.columns = unique

    if plan.get("trim_strings", True):
        for col in out.select_dtypes(include=["object", "string"]).columns:
            out[col] = out[col].map(lambda x: x.strip() if isinstance(x, str) else x)

    # Category mappings are explicit mappings, never fuzzy replacements.
    for col, mapping in plan.get("category_mappings", {}).items():
        target = _normalize_name(col) if plan.get("normalize_column_names", True) else col
        if target in out.columns:
            out[target] = out[target].replace(mapping)

    for col in plan.get("numeric_columns", []):
        target = _normalize_name(col) if plan.get("normalize_column_names", True) else col
        if target in out.columns:
            out[target] = pd.to_numeric(out[target], errors="coerce")

    for col in plan.get("parse_dates", []):
        target = _normalize_name(col) if plan.get("normalize_column_names", True) else col
        if target in out.columns:
            out[target] = pd.to_datetime(out[target], errors="coerce")

    if plan.get("drop_exact_duplicates", True):
        out = out.drop_duplicates().reset_index(drop=True)

    return out
