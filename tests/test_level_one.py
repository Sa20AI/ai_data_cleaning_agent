"""Speed on wide tables, an honest score, and database and API values."""

import time
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import pytest

from src.auto_clean import auto_clean
from src.column_quality_agent import analyze_column_quality
from src.connectors import load_source
from src.quality_metrics import calculate_quality_metrics, column_quality_report, derive_rules
from src.recommendation_agent import RecommendationBatch, generate_recommendations


def test_wide_tables_do_not_slow_down_with_every_pair_of_columns():
    rng, rows = np.random.default_rng(0), 2_000

    def seconds(columns):
        df = pd.DataFrame({
            f"c{i}": rng.integers(0, 90, rows) if i % 2 else rng.choice(list("ABCDEFGH"), rows)
            for i in range(columns)
        }).mask(rng.random((rows, columns)) < 0.05).astype(object)
        start = time.perf_counter()
        auto_clean(df, {})
        return time.perf_counter() - start

    seconds(5)
    # Four times the columns has sixteen times the pairs.
    assert seconds(48) < 10 * seconds(12)


def test_linked_columns_and_meaningful_blanks_are_still_found():
    city = np.arange(300) % 10
    df = pd.DataFrame({
        "id": np.arange(300),
        "venue": [f"Venue {chr(65 + c)}" for c in city], "city": [f"City {chr(75 + c // 2)}" for c in city],
        "result": np.where(np.arange(300) % 3 == 0, "Out", "Safe"),
    })
    df["how_out"] = np.where(df["result"] == "Out", "Caught", None)
    df.loc[::17, "city"] = None
    out, audit = auto_clean(df, {})
    assert out["city"].tolist() == [f"City {chr(75 + c // 2)}" for c in city]
    assert audit["meaningful_blanks"]["how_out"].startswith("Blank when result is Safe")


RULES = derive_rules(
    pd.DataFrame(columns=["dept", "qty", "price", "total"]), {"dept": "category"},
    relationships=[{"result": "total", "a": "qty", "b": "price", "op": "×", "rows_checked": 9}],
)


def table(**changes):
    return pd.DataFrame({"dept": ["HR"] * 8 + ["Ops"] * 2, "qty": [2] * 10,
                         "price": [5.0] * 10, "total": [10.0] * 10, **changes})


def test_consistency_is_measured_and_not_assumed():
    assert calculate_quality_metrics(table(), RULES)["consistency"] == 100
    spelling = table(dept=["HR"] * 6 + ["hr", " HR"] + ["Ops"] * 2)
    assert calculate_quality_metrics(spelling, RULES)["consistency"] == 90
    # Cleaning reports a wrong total but does not fix it, so the score must show it.
    assert calculate_quality_metrics(table(total=[10.0] * 9 + [99.0]), RULES)["consistency"] == 95
    # Money stored as text is still checked before cleaning.
    assert calculate_quality_metrics(table(total=["$10.00"] * 9 + ["$99"]), RULES)["consistency"] == 95


def test_column_report_uses_the_same_rules_as_the_score():
    rules = {**RULES, "numeric_ranges": {"qty": {"min": 0}, "price": [0, 4]}}
    report = column_quality_report(table(total=[10.0] * 5 + [99.0] * 5), rules).set_index("Column")
    assert report.loc["qty", "Validity (%)"] == 100 and report.loc["price", "Validity (%)"] == 0
    assert report.loc["total", "Consistency (%)"] == 50
    health, _ = analyze_column_quality(table(total=[10.0] * 5 + [99.0] * 5), rules)
    assert health.set_index("column").loc["price", "quality_status"] == "Critical"


def api(payload, **config):
    with patch("src.connectors.requests.get", return_value=Mock(json=lambda: payload)):
        return load_source({"type": "api", "url": "https://example.com", **config})


def test_api_records_with_lists_can_be_cleaned():
    rows = [{"id": i, "tags": ["a", "b"], "home": {"city": "Pune"}} for i in range(6)]
    df = api({"data": {"items": rows}}, records_path="data.items")
    out, _ = auto_clean(df, {})
    assert out["home_city"].eq("Pune").all() and out["tags"].iloc[0] == '["a", "b"]'
    with pytest.raises(ValueError, match="data.wrong"):
        api({"data": {}}, records_path="data.wrong")


def test_times_with_a_zone_are_stored_in_utc():
    times = pd.date_range("2024-01-01", periods=6, tz="Asia/Kolkata")
    with patch("src.connectors.pd.read_sql_query", return_value=pd.DataFrame({"created_at": times})):
        df = load_source({"type": "sql", "url": "sqlite://", "query": "SELECT 1"})
    assert df["created_at"].iloc[0] == pd.Timestamp("2023-12-31 18:30")


def test_disliked_advice_reaches_the_ai(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test")
    patterns = [
        {"column": "salary", "recommendation": "Delete the row", "finding": "Needs Improvement"},
        {"column": "salary", "recommendation": "Check payroll", "finding": "Generally Helpful"},
        {"column": "other", "recommendation": "Guess it", "finding": "Needs Improvement"},
    ]
    with patch("src.recommendation_agent.ask", return_value=RecommendationBatch(recommendations=[])) as ask:
        generate_recommendations({"anomalies": [{"column": "salary", "reason": "Negative"}]}, {}, patterns)
    prompt = ask.call_args[0][0]
    assert "Delete the row" in prompt and "Check payroll" not in prompt and "Guess it" not in prompt
