"""State and small helpers shared by every page."""

from __future__ import annotations

import re
from collections import OrderedDict
from pathlib import Path

import pandas as pd
import streamlit as st

from .monitoring import LOG_FILE


SHORT = 5      # rows shown for history
LONG = 10      # rows shown for findings and previews

EMPTY_RUN = {
    "source_name": None,
    "source_hash": None,
    "raw_df": None,
    "result": None,
    "cleaned_df": None,
    "config": None,
    "comparison": None,
    "before": None,
    "after": None,
    "groups": None,
    "recommendations": None,
    "final_df": None,
    "published": False,
    "outputs": None,
}


def init_state():
    for key, value in EMPTY_RUN.items():
        if key not in st.session_state:
            st.session_state[key] = value


def reset_state(**keep):
    for key, value in EMPTY_RUN.items():
        st.session_state[key] = keep.get(key, value)
    st.session_state.pop("review_editor", None)


def require_result():
    """Return the current result, or explain what to do and stop the page."""
    result = st.session_state.get("result")
    if not result:
        st.info("Clean a file first, and the results will appear here.")
        st.page_link("Pages/1_Quick_Clean.py", label="Clean a file",
                     icon=":material/arrow_forward:")
        st.stop()
    return result


def metric_row(items):
    """Show up to four numbers in one row. Each item is (label, value[, help])."""
    for column, item in zip(st.columns(4), items):
        value = f"{item[1]:,}" if isinstance(item[1], int) else item[1]
        column.metric(item[0], value, help=item[2] if len(item) > 2 else None, border=True)


def short_table(data, limit, alt, noun="rows", **options):
    """Show a few rows and say how many more there are."""
    st.dataframe(data.head(limit), hide_index=True, alt=alt, **options)
    if len(data) > limit:
        st.caption(f"Showing {limit} of {len(data):,} {noun}. Download the file to see all of them.")


def csv_bytes(data: pd.DataFrame) -> bytes:
    return data.to_csv(index=False).encode("utf-8-sig")


def safe_stem(name) -> str:
    stem = re.sub(r"[^\w\- ]+", "_", Path(str(name).replace("\\", "/")).stem).strip(" _")
    return stem or "dataset"


def summarise_steps(steps) -> pd.DataFrame:
    """Combine the audit steps into one line per kind of action."""
    rows = OrderedDict()
    for step in steps:
        if "stage" not in step:
            continue
        key = (step["stage"], step["action"])
        row = rows.setdefault(key, {"Stage": key[0], "What was done": key[1],
                                    "Count": 0, "Columns": [], "Why": step["reason"]})
        row["Count"] += step["count"]
        if step.get("column") and step["column"] not in row["Columns"]:
            row["Columns"].append(step["column"])
    table = pd.DataFrame(rows.values(), columns=["Stage", "What was done", "Count", "Columns", "Why"])
    table["Columns"] = table["Columns"].map(
        lambda c: ", ".join(c[:3]) + (f" and {len(c) - 3} more" if len(c) > 3 else "")
    )
    return table


@st.cache_data(show_spinner=False, max_entries=2)
def _parse_log(path: str, modified: float, size: int) -> pd.DataFrame:
    rows = []
    with open(path, encoding="utf-8", errors="replace") as file:
        for line in file:
            parts = line.rstrip("\n").split(" | ", 3)
            if len(parts) == 4:
                rows.append(parts)
    return pd.DataFrame(rows, columns=["Time", "Level", "Logger", "Message"])


def load_log() -> pd.DataFrame:
    if not LOG_FILE.exists():
        return pd.DataFrame(columns=["Time", "Level", "Logger", "Message"])
    info = LOG_FILE.stat()
    return _parse_log(str(LOG_FILE), info.st_mtime, info.st_size)


def pipeline_runs(log: pd.DataFrame) -> pd.DataFrame:
    """One line per finished run, newest first."""
    done = log[log["Message"].str.startswith(("PIPELINE COMPLETED", "PIPELINE FAILED"))]
    message = done["Message"]
    return pd.DataFrame({
        "Time": done["Time"],
        "Outcome": message.str.startswith("PIPELINE COMPLETED").map(
            {True: "Completed", False: "Failed"}
        ),
        "Seconds": pd.to_numeric(message.str.extract(r"([\d.]+) seconds")[0], errors="coerce"),
        "Rows": pd.to_numeric(message.str.extract(r"Rows processed: (\d+)")[0], errors="coerce"),
    }).iloc[::-1].reset_index(drop=True)
