from __future__ import annotations
import json
from pathlib import Path
from typing import Any
import pandas as pd
import requests
from sqlalchemy import create_engine, text


def load_source(config: dict) -> pd.DataFrame:
    kind = config["type"].lower()

    if kind == "csv":
        return pd.read_csv(config["path"])

    if kind in {"excel", "xlsx", "xls"}:
        return pd.read_excel(config["path"], sheet_name=config.get("sheet_name", 0))

    if kind == "sql":
        # Use a read-only DB account and a SELECT-only query in config.
        query = config["query"].strip()
        if not query.lower().startswith(("select", "with")):
            raise ValueError("SQL source only accepts SELECT/WITH queries.")
        url = config.get("url")
        if not url:
            import os
            url = os.getenv("DATABASE_URL")
        if not url:
            raise ValueError("Set source.url or DATABASE_URL.")
        engine = create_engine(url, pool_pre_ping=True)
        try:
            with engine.connect() as conn:
                return pd.read_sql_query(text(query), conn)
        finally:
            engine.dispose()

    if kind == "api":
        url = config["url"]
        headers = dict(config.get("headers", {}))
        token_env = config.get("token_env")
        if token_env:
            import os
            token = os.getenv(token_env)
            if token:
                headers["Authorization"] = f"Bearer {token}"
        response = requests.get(
            url,
            headers=headers,
            params=config.get("params", {}),
            timeout=config.get("timeout_seconds", 30)
        )
        response.raise_for_status()
        payload = response.json()
        records_path = config.get("records_path")
        if records_path:
            for part in records_path.split("."):
                payload = payload[part]
        if isinstance(payload, dict):
            payload = [payload]
        if not isinstance(payload, list):
            raise ValueError("API response must be a list of records or a configured records_path.")
        return pd.json_normalize(payload)

    raise ValueError(f"Unsupported source type: {kind}")


def save_outputs(df: pd.DataFrame, report: dict, output_dir: str, stem: str = "cleaned_data"):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / f"{stem}.csv"
    parquet_path = out / f"{stem}.parquet"
    report_path = out / f"{stem}_report.json"
    df.to_csv(csv_path, index=False)
    df.to_parquet(parquet_path, index=False)
    report_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return {"csv": str(csv_path), "parquet": str(parquet_path), "report": str(report_path)}
