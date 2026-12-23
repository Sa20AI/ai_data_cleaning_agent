from __future__ import annotations
import re, unicodedata
from typing import Any
import numpy as np
import pandas as pd

DEFAULT_MISSING_TOKENS = {"", "na", "n/a", "nan", "none", "null", "nil", "missing", "unknown", "-", "--", "?"}

def norm_col(name):
    s = unicodedata.normalize("NFKC", str(name))
    s = re.sub(r"[\u200b-\u200f\uFEFF]", "", s)
    s = re.sub(r"[^a-zA-Z0-9]+", "_", s.strip().lower()).strip("_")
    return s or "unnamed_column"

def unique_cols(cols):
    seen, out = {}, []
    for c in cols:
        base = norm_col(c)
        seen[base] = seen.get(base, 0) + 1
        out.append(base if seen[base] == 1 else f"{base}_{seen[base]}")
    return out

def clean_text(x, collapse=True):
    if not isinstance(x, str): return x
    x = unicodedata.normalize("NFKC", x)
    x = re.sub(r"[\u200b-\u200f\uFEFF]", "", x)
    x = "".join(ch for ch in x if ch.isprintable() or ch in "\t\n\r").strip()
    return re.sub(r"\s+", " ", x) if collapse else x

def numeric_value(x, decimal=".", thousands=","):
    if pd.isna(x): return np.nan
    if isinstance(x, (int, float, np.number)) and not isinstance(x, bool): return x
    s = str(x).strip()
    if not s: return np.nan
    neg = s.startswith("(") and s.endswith(")")
    if neg: s = s[1:-1]
    s = re.sub(r"(?i)\b(?:INR|USD|EUR|GBP|RS\.?)\b", "", s)
    s = re.sub(r"[₹$€£¥]", "", s).replace("\u00a0", "").replace(" ", "")
    if thousands: s = s.replace(thousands, "")
    if decimal and decimal != ".": s = s.replace(decimal, ".")
    s = s.replace("%", "")
    s = re.sub(r"[^0-9eE+\-.]", "", s)
    try:
        n = float(s)
        return -n if neg else n
    except ValueError:
        return np.nan

def clean_dataframe(df: pd.DataFrame, plan: dict):
    out = df.copy(deep=True)
    audit = []
    before_rows, before_cols = len(out), len(out.columns)

    if plan.get("normalize_column_names", True):
        old = list(map(str, out.columns))
        out.columns = unique_cols(out.columns)
        audit.append({"action":"normalize_column_names","before":old,"after":list(out.columns)})

    if plan.get("normalize_text", True):
        for c in out.select_dtypes(include=["object","string"]).columns:
            out[c] = out[c].map(lambda x: clean_text(x, plan.get("collapse_whitespace", True)))

    if plan.get("standardize_missing_values", True):
        tokens = {str(x).strip().casefold() for x in plan.get("missing_tokens", DEFAULT_MISSING_TOKENS)}
        for c in out.columns:
            out[c] = out[c].map(lambda x: pd.NA if isinstance(x, str) and x.strip().casefold() in tokens else x)
        audit.append({"action":"standardize_missing_values","tokens":sorted(tokens)})

    if plan.get("drop_exact_duplicates", True):
        subset = plan.get("duplicate_subset") or None
        if subset:
            subset = [norm_col(c) if plan.get("normalize_column_names", True) else c for c in subset]
            subset = [c for c in subset if c in out.columns]
        n = len(out)
        out = out.drop_duplicates(subset=subset, keep=plan.get("duplicate_keep","first"))
        audit.append({"action":"drop_duplicates","removed":n-len(out),"subset":subset})

    for raw in plan.get("numeric_columns", []):
        c = norm_col(raw) if plan.get("normalize_column_names", True) else raw
        if c in out.columns:
            old_null = int(out[c].isna().sum())
            out[c] = out[c].map(lambda x: numeric_value(x, plan.get("decimal_separator","."), plan.get("thousands_separator",",")))
            audit.append({"action":"parse_numeric","column":c,"new_nulls":max(0,int(out[c].isna().sum())-old_null)})

    for raw in plan.get("date_columns", plan.get("parse_dates", [])):
        c = norm_col(raw) if plan.get("normalize_column_names", True) else raw
        if c in out.columns:
            old_null = int(out[c].isna().sum())
            out[c] = pd.to_datetime(out[c], errors="coerce", dayfirst=plan.get("dayfirst",False), format=plan.get("date_format"))
            audit.append({"action":"parse_date","column":c,"new_nulls":max(0,int(out[c].isna().sum())-old_null)})

    for raw, mapping in plan.get("boolean_mappings", {}).items():
        c = norm_col(raw) if plan.get("normalize_column_names", True) else raw
        if c in out.columns:
            m = {str(k).strip().casefold():v for k,v in mapping.items()}
            out[c] = out[c].map(lambda x: m.get(str(x).strip().casefold(),x) if not pd.isna(x) else x)
            audit.append({"action":"boolean_mapping","column":c})

    for raw, mapping in plan.get("category_mappings", {}).items():
        c = norm_col(raw) if plan.get("normalize_column_names", True) else raw
        if c in out.columns:
            out[c] = out[c].replace(mapping)
            audit.append({"action":"category_mapping","column":c})

    # Missing-value treatment is opt-in and configurable per column.
    strategies = plan.get("missing_strategies", {})
    default = plan.get("default_missing_strategy", "preserve")
    for c in list(out.columns):
        spec = strategies.get(c, default)
        val = plan.get("missing_constant_value")
        if isinstance(spec, dict):
            val, strategy = spec.get("value", val), spec.get("strategy","preserve")
        else: strategy = spec
        n = int(out[c].isna().sum())
        if not n: continue
        if strategy == "preserve": pass
        elif strategy == "constant": out[c] = out[c].fillna(val)
        elif strategy == "mean":
            if pd.api.types.is_numeric_dtype(out[c]): out[c] = out[c].fillna(out[c].mean())
        elif strategy == "median":
            if pd.api.types.is_numeric_dtype(out[c]): out[c] = out[c].fillna(out[c].median())
        elif strategy == "mode":
            modes = out[c].mode(dropna=True)
            if not modes.empty: out[c] = out[c].fillna(modes.iloc[0])
        elif strategy == "ffill": out[c] = out[c].ffill()
        elif strategy == "bfill": out[c] = out[c].bfill()
        elif strategy == "interpolate":
            if pd.api.types.is_numeric_dtype(out[c]): out[c] = out[c].interpolate(limit_area="inside")
        elif strategy == "drop_rows": out = out.loc[out[c].notna()].copy()
        elif strategy == "drop_column": out = out.drop(columns=[c])
        else: raise ValueError(f"Unsupported missing strategy {strategy!r} for {c!r}")
        audit.append({"action":f"missing_{strategy}","column":c,"missing_before":n,"missing_after":int(out[c].isna().sum()) if c in out else 0})

    # Optional range clipping: off unless explicitly configured.
    for raw, bounds in plan.get("numeric_ranges", {}).items():
        c = norm_col(raw) if plan.get("normalize_column_names", True) else raw
        if c in out:
            s = pd.to_numeric(out[c], errors="coerce")
            out[c] = s.clip(lower=bounds.get("min"), upper=bounds.get("max"))
            audit.append({"action":"clip_numeric_range","column":c})

    if plan.get("drop_all_empty_columns", False):
        cols = [c for c in out if out[c].isna().all()]
        out = out.drop(columns=cols)
        if cols: audit.append({"action":"drop_all_empty_columns","columns":cols})

    if plan.get("drop_constant_columns", False):
        cols = [c for c in out if out[c].nunique(dropna=False) <= 1]
        out = out.drop(columns=cols)
        if cols: audit.append({"action":"drop_constant_columns","columns":cols})

    audit.append({"action":"summary","rows_before":before_rows,"rows_after":len(out),"columns_before":before_cols,"columns_after":len(out.columns),"missing_cells_after":int(out.isna().sum().sum())})
    return out.reset_index(drop=True), {"steps":audit}

def apply_cleaning_plan(df, plan):
    cleaned, _ = clean_dataframe(df, plan)
    return cleaned
