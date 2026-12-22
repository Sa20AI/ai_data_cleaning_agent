from __future__ import annotations
import pandas as pd


def profile_dataframe(df: pd.DataFrame) -> dict:
    columns = []
    for name in df.columns:
        s = df[name]
        examples = s.dropna().astype(str).head(5).tolist()
        columns.append({
            "name": str(name),
            "dtype": str(s.dtype),
            "null_count": int(s.isna().sum()),
            "null_pct": round(float(s.isna().mean() * 100), 2),
            "unique_count": int(s.nunique(dropna=True)),
            "examples": examples
        })
    return {
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "exact_duplicate_rows": int(df.duplicated().sum()),
        "columns_profile": columns
    }
