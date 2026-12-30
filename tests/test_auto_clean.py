"""Tests for the judgement calls the cleaning engine makes."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import agent, ai_advisor
from src.ai_advisor import ColumnAdvice, Correction, DatasetAdvice, build_brief
from src.anomaly_detection import detect_anomalies
from src.approval import CLEAR, KEEP, PENDING, REMOVE, apply_decisions, group_anomalies
from src.auto_clean import auto_clean, find_relationships
from src.connectors import read_csv_bytes, save_outputs
from src.quality_metrics import calculate_quality_metrics
from src.value_parsing import detect_dayfirst, parse_date, parse_number, parse_number_values

CAFE = Path(__file__).resolve().parent.parent / "data" / "raw" / "dirty_cafe_sales.csv"


@pytest.fixture(scope="module")
def cafe():
    raw = read_csv_bytes(CAFE.read_bytes())
    return raw, *auto_clean(raw)


# ---------------------------------------------------------
# Parsing
# ---------------------------------------------------------

@pytest.mark.parametrize("text, expected", [
    ("$1,234.50", 1234.5), ("(500)", -500), ("12,34,567", 1234567), ("₹ 2,000", 2000),
    ("45%", 45), ("59k", 59000), ("1e3", 1000), ("thirty", 30), ("-7", -7),
    ("2 to 5", None), ("1/2", None), ("2007/08", None), ("Room 12", None), ("1,5", None), ("", None),
])
def test_numbers_are_parsed_strictly(text, expected):
    assert parse_number(text)[0] == expected


def test_units_must_agree():
    assert list(parse_number_values(["5 kg", "6kg"]).values()) == [5, 6]
    assert list(parse_number_values(["5 kg", "6 lb"]).values()) == [None, None]


def test_european_decimals_are_recognised():
    assert list(parse_number_values(["1.234,56", "12,5"]).values()) == [1234.56, 12.5]


def test_dates():
    assert parse_date("2020-02-30") is None
    assert parse_date("July 4th, 2024") == pd.Timestamp("2024-07-04")
    assert detect_dayfirst(["25/01/2024", "03/04/2024"]) == (True, True)
    assert parse_date("03/04/2024", dayfirst=True) == pd.Timestamp("2024-04-03")


# ---------------------------------------------------------
# Structure, types and consistency
# ---------------------------------------------------------

def test_blank_rows_repeated_headers_and_totals_are_removed():
    raw = read_csv_bytes(
        b"city,sales,note\nPune,10,a\n,,\ncity,sales,note\nDelhi,20,b\nGoa,5,c\nAgra,7,d\nSalem,8,e\nTotal,50,\n"
    )
    cleaned, _ = auto_clean(raw)
    assert cleaned["city"].tolist() == ["Pune", "Delhi", "Goa", "Agra", "Salem"]
    assert cleaned["sales"].tolist() == [10, 20, 5, 7, 8]


def test_codes_keep_leading_zeros():
    cleaned, _ = auto_clean(read_csv_bytes(b"zip,n\n00501,1\n02134,2\n"))
    assert cleaned["zip"].tolist() == ["00501", "02134"]


def test_spellings_merge_but_different_things_stay_apart():
    raw = pd.DataFrame({"v": ["C++", "C#", "Plan A", "Plan B"] * 12, "n": range(48),
                        "city": ["London"] * 45 + ["london", "LONDON ", "Lomdon"]})
    cleaned, _ = auto_clean(raw)
    assert set(cleaned["v"]) == {"C++", "C#", "Plan A", "Plan B"}
    assert set(cleaned["city"]) == {"London"}


def test_values_in_another_form_are_not_erased():
    raw = pd.DataFrame({"season": ["2009", "2010", "2011", "2012"] * 20 + ["2007/08"] * 10,
                        "n": range(90)})
    cleaned, _ = auto_clean(raw)
    assert (cleaned["season"] == "2007/08").sum() == 10


def test_duplicates_are_found_after_conversion():
    cleaned, _ = auto_clean(pd.DataFrame({"a": ["1", "1.0", "2"], "b": ["x", "x", "y"]}))
    assert len(cleaned) == 2


def test_placeholder_numbers_and_impossible_ages_are_cleared():
    raw = pd.DataFrame({"pay": ["50000", "51000", "49000", "52000", "-999999", "50500"],
                        "age": ["30", "41", "29", "450", "33", "37"]})
    cleaned, _ = auto_clean(raw, {"gap_filling": "exact"})
    assert pd.isna(cleaned.loc[4, "pay"]) and pd.isna(cleaned.loc[3, "age"])


# ---------------------------------------------------------
# Filling gaps
# ---------------------------------------------------------

def test_cafe_file_is_repaired(cafe):
    raw, cleaned, audit = cafe
    assert not cleaned.isin(["ERROR", "UNKNOWN"]).any().any()
    assert audit["summary"]["recovered"] > 1_900
    numbers = cleaned[["quantity", "price_per_unit", "total_spent"]]
    assert numbers.notna().all().all()
    assert np.allclose(numbers["quantity"].astype(float) * numbers["price_per_unit"], numbers["total_spent"])


def test_recovered_values_match_the_hidden_truth(cafe):
    _, cleaned, _ = cafe
    columns = ["item", "quantity", "price_per_unit", "total_spent"]
    truth = cleaned[cleaned["item"] != "Unknown"].dropna()[columns].astype(str).reset_index(drop=True)
    hidden, rng = truth.copy(), np.random.default_rng(1)
    mask = rng.random(truth.shape) < 0.08
    hidden = hidden.mask(mask)
    result, _ = auto_clean(hidden, {"gap_filling": "exact", "drop_exact_duplicates": False})

    recovered = correct = 0
    for i, column in enumerate(columns):
        got, real = result[column][mask[:, i]].dropna(), truth[column]
        if column != "item":
            got, real = got.astype(float), real.astype(float)
        recovered += len(got)
        correct += int((got == real.loc[got.index]).sum())
    assert recovered > 0.7 * mask.sum()
    assert correct == recovered


def test_blank_that_means_not_applicable_is_left_alone():
    rng = np.random.default_rng(0)
    out = (rng.random(400) < 0.2).astype(int)
    raw = pd.DataFrame({"out": out, "how_out": np.where(out == 1, "bowled", None), "ball": range(400)})
    cleaned, audit = auto_clean(raw)
    assert cleaned["how_out"].isna().sum() == (out == 0).sum()
    assert "out is 0" in audit["meaningful_blanks"]["how_out"]


def test_personal_details_are_never_invented():
    raw = pd.DataFrame({"full_name": ["Ann Lee", None, "Bo Ray", "Cy Dee"], "email": ["a@x.com", "b@x.com", None, "c@x.com"],
                        "score": ["1", "2", "3", "4"]})
    cleaned, audit = auto_clean(raw)
    assert cleaned["full_name"].isna().sum() == 1 and cleaned["email"].isna().sum() == 1
    assert {item["column"] for item in audit["leftovers"]} == {"full_name", "email"}


def test_leftover_rows_can_be_removed():
    raw = pd.DataFrame({"full_name": ["Ann Lee", None, "Bo Ray"], "score": ["1", "2", "3"]})
    assert len(auto_clean(raw, {"leftover_rows": "drop"})[0]) == 2


def test_input_is_not_modified_and_every_change_is_logged():
    raw = pd.DataFrame({"dept": ["HR", "HR", "hr"], "n": ["1", "2", "3"]})
    copy = raw.copy()
    _, audit = auto_clean(raw)
    pd.testing.assert_frame_equal(raw, copy)
    assert audit["changes"][["data_row", "before", "after"]].values.tolist() == [[3, "hr", "HR"]]


def test_all_blank_file_is_refused():
    with pytest.raises(ValueError, match="every row was blank"):
        auto_clean(pd.DataFrame({"a": [None, " "]}))


# ---------------------------------------------------------
# AI advice
# ---------------------------------------------------------

def _advice(column, **values):
    return ColumnAdvice(**{"column": column, "meaning": "", "kind": "category", "corrections": [],
                           "missing": "estimate", "min_value": None, "max_value": None, **values})


def test_ai_advice_changes_the_output_but_only_when_it_fits(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test")
    monkeypatch.setattr(ai_advisor, "_ask_model", lambda brief: DatasetAdvice(
        summary="Staff", concerns=[], columns=[
            _advice("city", corrections=[Correction(old="Bombay", new="Mumbai"),
                                         Correction(old="Mumbai", new="Atlantis")]),
            _advice("team", kind="numeric"),
        ],
    ))
    raw = pd.DataFrame({"city": ["Mumbai", "Bombay"] * 10, "team": ["red", "blue"] * 10, "n": range(20)})
    result = agent.run_pipeline(raw, {"cleaning": {"numeric_columns": [], "category_mappings": {}}})
    assert result["planner"]["used"] == "ai"
    assert set(result["cleaned_df"]["city"]) == {"Mumbai"}
    assert set(result["cleaned_df"]["team"]) == {"red", "blue"}


def test_ai_failure_falls_back_and_says_so(monkeypatch):
    def fail(brief):
        raise RuntimeError("Error code: 429 insufficient_quota")

    monkeypatch.setenv("GROQ_API_KEY", "test")
    monkeypatch.setattr(ai_advisor, "_ask_model", fail)
    result = agent.run_pipeline(pd.DataFrame({"a": ["1", "2"]}), {})
    assert result["planner"]["used"] == "rules"
    assert "usage limit" in result["planner"]["reason"]


def test_private_values_are_not_sent_to_the_ai():
    brief = str(build_brief(pd.DataFrame({
        "full_name": ["Zelda Quux", "Orin Blat"], "email": ["zq@secret.com", "ob@secret.com"],
        "phone": ["5550001", "5550002"], "customer_id": ["K991", "K992"],
        "comments": ["call my wife", "gate code 7"], "amount": ["1", "2"],
    })))
    for private in ("Zelda", "secret.com", "5550001", "K991", "gate code"):
        assert private not in brief


def test_supervisor_retry_uses_a_safer_plan():
    state = {"validation": {"passed": False}, "repair_round": 0, "config": {},
             "plan": {"mode": "auto", "column_advice": {"a": {}}}}
    retry = agent.supervisor_node(state)
    assert retry["status"] == "retry" and retry["plan"]["cautious"] and not retry["plan"]["column_advice"]


# ---------------------------------------------------------
# Checks, scores, review and saving
# ---------------------------------------------------------

def test_anomalies_are_found_in_any_dataset():
    df = pd.DataFrame({"staff_id": range(12), "salary": [50, 51, 52, 49, 50, 51, 53, 48, 50, 52, 9000, -4]})
    reasons = {a["reason"] for a in detect_anomalies(df)["anomalies"]}
    assert reasons == {"Negative value detected", "Statistical outlier detected"}


def test_filling_cells_with_junk_does_not_raise_the_score():
    df = pd.DataFrame({"a": ["x", None, "y"], "b": ["1", "2", None]})
    assert calculate_quality_metrics(df.fillna("ERROR"))["completeness"] == \
        calculate_quality_metrics(df)["completeness"] < 100


def test_review_decisions_change_the_data():
    df = pd.DataFrame({"price": [5.0, -1.0, 6.0], "age": [20, 21, -3]})
    found = detect_anomalies(df)
    groups = group_anomalies(found)
    with pytest.raises(ValueError):
        apply_decisions(df, found, groups)
    groups["decision"] = groups["column"].map({"price": CLEAR, "age": REMOVE})
    final, effect = apply_decisions(df, found, groups)
    assert effect == {"values_cleared": 1, "rows_removed": 1}
    assert len(final) == 2 and pd.isna(final.loc[1, "price"])
    assert PENDING != KEEP


@pytest.mark.parametrize("data", [
    "name;n\nJosé;1\n".encode("cp1252"), "name\tn\nJosé\t1\n".encode("utf-16"), "name,n\nJosé,1\n".encode("utf-8-sig"),
])
def test_common_file_encodings_and_separators(data):
    df = read_csv_bytes(data)
    assert df.columns.tolist() == ["name", "n"] and df.loc[0, "name"] == "José"


def test_mixed_columns_can_be_saved(tmp_path):
    paths = save_outputs(pd.DataFrame({"m": [1, "A2", None]}), {}, str(tmp_path), "x")
    assert all(Path(p).exists() for p in paths.values())


# ---------------------------------------------------------
# Small files
# ---------------------------------------------------------

def small_orders():
    return pd.DataFrame({
        "product": ["Laptop", "Mouse", "Keyboard", "Mouse", "Laptop", "Mouse", "Keyboard", "Mouse"],
        "quantity": [1, 2, None, 3, 2, 4, 2, 5],
        "unit_price": [50000, 500, 1500, None, 50000, 500, 1500, 500],
        "total": [50000, None, 4500, 1500, 100000, 2000, 3000, 2500],
    })


def test_small_file_gaps_follow_the_formula_not_the_typical_value():
    cleaned, audit = auto_clean(small_orders())
    assert cleaned["total"].tolist()[1] == 1000
    assert cleaned["quantity"].tolist()[2] == 3
    assert cleaned["unit_price"].tolist()[3] == 500
    assert (cleaned["quantity"] * cleaned["unit_price"] == cleaned["total"]).all()


def test_small_file_formula_needs_every_row_to_match():
    orders = small_orders()
    orders.loc[7, "total"] = 9999
    _, audit = auto_clean(orders)
    assert audit["relationships"] == []


def test_small_random_tables_do_not_produce_formulas():
    rng = np.random.default_rng(0)
    found = 0
    for _ in range(300):
        table = pd.DataFrame(rng.integers(1, 10, (7, 5)), columns=list("abcde"))
        found += bool(find_relationships(table, dict.fromkeys(table, "numeric")))
    assert found == 0


@pytest.mark.parametrize("unclear, expected", [
    ("07/01/2026", "2026-01-07"), ("01/07/2026", "2026-01-07"),
])
def test_unclear_date_is_read_to_fit_the_other_dates(unclear, expected):
    dates = [f"2026-01-{d:02d}" for d in range(3, 15)]
    dates[4] = unclear
    cleaned, audit = auto_clean(
        pd.DataFrame({"order_date": dates, "n": range(12)}), {"dayfirst": False})
    assert cleaned["order_date"].iloc[4] == pd.Timestamp(expected)
    assert any("fits the other dates" in note for note in audit["notes"])


def test_two_missing_inputs_are_estimated_as_a_pair_that_occurs(cafe):
    raw, cleaned, audit = cafe
    prices = pd.to_numeric(raw["Price Per Unit"], errors="coerce").dropna().unique()
    assert set(cleaned["price_per_unit"].dropna()) <= set(prices)
    assert set(cleaned["quantity"].dropna()) <= {1, 2, 3, 4, 5}


def test_ai_advice_to_leave_blank_still_labels_categories():
    raw = pd.DataFrame({
        "order_id": range(100, 140),
        "payment": ["Cash", "Card", None, "Cash"] * 10,
        "joined": [f"2024-0{i % 9 + 1}-11" if i % 5 else None for i in range(40)],
        "score": [i if i % 4 else None for i in range(40)],
    })
    advice = {c: {"missing": "leave_blank"} for c in raw}
    cleaned, _ = auto_clean(raw, {"column_advice": advice})
    assert (cleaned["payment"] == "Unknown").sum() == 10
    assert cleaned["score"].isna().sum() == 10 and cleaned["joined"].isna().sum() == 8


def test_the_ai_is_told_when_it_sees_only_a_sample():
    brief = build_brief(pd.DataFrame({"order_id": range(6000), "size": ["S", "M"] * 3000}))
    assert (brief["rows_in_table"], brief["rows_sampled"]) == (6000, 5000)


def test_ai_corrections_keep_related_columns_in_step():
    teams = ["Reds", "Blues", "Greens", "Old Name", "New Name"]
    raw = pd.DataFrame({
        "id": range(60),
        "home": [teams[i % 5] for i in range(60)],
        "away": [teams[(i + 1) % 5] for i in range(60)],
    })
    raw["winner"] = raw["home"].where(raw["id"] % 2 == 0, raw["away"])
    raw["colour"] = ["Old Name", "Teal", "Pink"] * 20
    advice = {
        "home": {"corrections": {"Old Name": "New Name"}},
        "away": {"corrections": {"New Name": "Old Name"}},
    }
    cleaned, audit = auto_clean(raw, {"column_advice": advice})
    for column in ("home", "away", "winner"):
        assert "Old Name" not in set(cleaned[column])
    assert ((cleaned["winner"] == cleaned["home"]) | (cleaned["winner"] == cleaned["away"])).all()
    assert (cleaned["colour"] == "Old Name").sum() == 20
    assert any("'away'" in note for note in audit["notes"])
