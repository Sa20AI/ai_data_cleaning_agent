"""Clean January once, and February should need no work unless something is wrong."""

import json

import numpy as np
import pandas as pd
import pytest

import run
from src import recipes
from src.agent import run_pipeline
from src.approval import CLEAR, KEEP, PENDING, group_anomalies
from src.auto_clean import auto_clean
from src.drift_detection import create_baseline, detect_drift
from src.publishing import remember
from src.recipes import find_recipe, load_recipe, recall_decisions, save_recipe, series_name


def month(number, refunds=2, rows=200, refund=-50, **changes):
    rng = np.random.default_rng(number)
    df = pd.DataFrame({
        "order_id": np.arange(rows) + number * 10_000,
        "customer_name": [f"Person {number}-{i}" for i in range(rows)],
        "region": rng.choice(["North", "South", "East"], rows, p=[.5, .3, .2]),
        "price": rng.integers(90, 110, rows),
        "order_date": [f"2024-{number:02d}-{i % 28 + 1:02d}" for i in range(rows)],
    })
    df.loc[:refunds - 1, "price"] = refund
    return df.assign(**changes)


def clean(df, recipe=None, name="sales_jan.csv"):
    config = recipes.apply_recipe({"llm_enabled": False, "source": {"path": name}, "cleaning": {}}, recipe)
    result = run_pipeline(df.astype(object), config)
    groups = recall_decisions(group_anomalies(result["anomalies"]), recipe, result["anomalies"],
                              len(result["cleaned_df"]))
    return config, result, groups


def approve(df, name, decision=KEEP, recipe=None):
    config, result, groups = clean(df, recipe, name)
    groups.loc[groups["decision"] == PENDING, "decision"] = decision
    return load_recipe(remember(df, result, groups, result["cleaned_df"], config, name))


# ---------------------------------------------------------
# Finding a recipe
# ---------------------------------------------------------

@pytest.mark.parametrize("name, expected", [
    ("sales_jan.csv", "sales"), ("sales_feb_2024.csv", "sales"), ("Sales-2024-03 (1).xlsx", "sales"),
    ("sales2024.csv", "sales"), ("report_q1_final_v2.csv", "report"), ("2024-01.csv", ""),
    ("marketing.csv", "marketing"),
])
def test_series_name(name, expected):
    assert series_name(name) == expected


def test_a_person_confirms_the_first_match_and_then_it_is_certain():
    approve(month(1), "sales_jan.csv")
    columns = month(1).columns
    assert find_recipe(columns, "sales_jan.csv")["certain"]
    february = find_recipe(columns, "sales_feb.csv")
    assert february["name"] == "sales_jan" and not february["certain"]

    approve(month(2), "sales_feb.csv", recipe=load_recipe("sales_jan"))
    assert find_recipe(columns, "sales_mar.csv")["certain"]
    assert not find_recipe(columns, "returns_mar.csv")["certain"]


def test_the_columns_have_to_agree():
    approve(month(1), "sales_jan.csv")
    assert find_recipe(["id", "name", "price"], "sales_jan.csv") is None
    match = find_recipe([*month(1).columns, "Coupon Code"], "sales_jan.csv")
    assert match["certain"] and match["new_columns"] == ["coupon_code"]


# ---------------------------------------------------------
# Remembering decisions
# ---------------------------------------------------------

def test_a_decision_is_reused_only_while_the_problem_is_similar():
    recipe = approve(month(1), "sales_jan.csv")
    assert recipe["decisions"][0]["decision"] == KEEP

    _, _, similar = clean(month(2, refunds=3), recipe)
    assert (similar["decision"] == KEEP).all() and similar["remembered"].all()
    _, _, common = clean(month(2, refunds=40), recipe)
    assert (common["decision"] == PENDING).all() and "more common" in common["last_time"].iloc[0]
    _, _, extreme = clean(month(2, refund=-90_000), recipe)
    assert PENDING in extreme["decision"].tolist()
    assert extreme["last_time"].str.contains("more extreme").any()


def test_reusing_a_decision_does_not_raise_its_limit():
    recipe = approve(month(1, refunds=2), "sales_jan.csv")
    recipe = approve(month(2, refunds=4), "sales_feb.csv", recipe=recipe)
    assert recipe["runs"] == 2 and recipe["decisions"][0]["count"] == 2
    _, _, groups = clean(month(3, refunds=8), recipe)
    assert (groups["decision"] == PENDING).all()


# ---------------------------------------------------------
# Remembering spellings and types
# ---------------------------------------------------------

def label_table(values):
    return pd.DataFrame({"id": range(len(values)), "team": values}, dtype=object)


def test_the_agreed_spelling_wins_even_when_it_is_rare_later():
    plan = {"recipe_spellings": {"team": ["HR", "Sales", "Marta"]}}
    out, _ = auto_clean(label_table(["hr"] * 20 + ["HR"] + ["sales"] * 20), plan)
    assert set(out["team"]) == {"HR", "Sales"}
    # Without the recipe, one Marta among many Marias looks like a typing mistake.
    names = label_table(["Maria"] * 60 + ["Marta"])
    assert set(auto_clean(names, {})[0]["team"]) == {"Maria"}
    assert set(auto_clean(names, plan)[0]["team"]) == {"Maria", "Marta"}


def test_corrections_carry_over_to_a_file_too_small_to_show_them():
    january = month(1, refunds=0)
    january.loc[5, "region"] = "Nortj"
    recipe = approve(january, "sales_jan.csv")
    assert recipe["corrections"] == {"region": {"Nortj": "North"}}
    small = month(2, refunds=0, rows=12, region=["Nortj"] + ["North", "South", "East"] * 3 + ["South"] * 2)
    _, result, _ = clean(small, recipe)
    assert "Nortj" not in set(result["cleaned_df"]["region"])


def test_ai_cannot_rename_an_agreed_spelling():
    plan = {"recipe_spellings": {"team": ["Bengaluru"]},
            "column_advice": {"team": {"corrections": {"Bengaluru": "Bangalore"}}}}
    out, audit = auto_clean(label_table(["Bengaluru"] * 9 + ["Bangalore"] * 9), plan)
    assert "Bengaluru" in set(out["team"]) and any("Ignored" in note for note in audit["notes"])


def test_a_type_that_no_longer_fits_is_reported_and_not_forced():
    out, audit = auto_clean(label_table(["red", "blue"] * 10), {"recipe_kinds": {"team": "numeric"}})
    assert set(out["team"]) == {"red", "blue"}
    assert any("The recipe says 'team' is numeric" in note for note in audit["notes"])


def test_recipes_and_baselines_hold_no_personal_values():
    approve(month(1), "sales_jan.csv")
    recipe = (recipes.RECIPE_DIR / "sales_jan.json").read_text(encoding="utf-8")
    from src.drift_detection import BASELINE_DIR
    baseline = (BASELINE_DIR / "sales_jan_baseline.json").read_text(encoding="utf-8")
    assert "North" in recipe and "Person 1" not in recipe + baseline


# ---------------------------------------------------------
# Change over time
# ---------------------------------------------------------

def test_new_ids_and_dates_are_not_a_change_but_prices_are(tmp_path):
    _, january, _ = clean(month(1))
    _, february, _ = clean(month(2))
    baseline = create_baseline(january["cleaned_df"], "sales", tmp_path)
    assert detect_drift(february["cleaned_df"], baseline)["drift_results"] == []
    dearer = february["cleaned_df"].assign(price=february["cleaned_df"]["price"] * 3)
    assert detect_drift(dearer, baseline)["overall_status"] == "High Drift"


# ---------------------------------------------------------
# Files
# ---------------------------------------------------------

def test_one_damaged_recipe_does_not_hide_the_others():
    approve(month(1), "sales_jan.csv")
    (recipes.RECIPE_DIR / "broken.json").write_text("{", encoding="utf-8")
    good, problems = recipes.load_recipes()
    assert [r["name"] for r in good] == ["sales_jan"] and "broken.json" in problems[0]


def test_a_new_dataset_does_not_overwrite_a_recipe_with_the_same_name():
    approve(month(1), "sales.csv")
    assert approve(label_table(["a", "b"] * 10), "sales.csv")["name"] == "sales_2"
    assert load_recipe("sales")["columns"][0] == "order_id"


# ---------------------------------------------------------
# The command line
# ---------------------------------------------------------

@pytest.fixture
def cli(tmp_path, monkeypatch):
    monkeypatch.setattr("sys.stdin", type("Terminal", (), {"isatty": lambda self: True})())
    monkeypatch.setattr("builtins.input", lambda _: "yes")

    def go(df, name, *arguments, **settings):
        df.to_csv(tmp_path / name, index=False)
        config = {"source": {"type": "csv", "path": name}, "output_dir": "out", "table_name": "sales",
                  "llm_enabled": False, **settings}
        (tmp_path / "c.json").write_text(json.dumps(config), encoding="utf-8")
        return run.main(["--config", str(tmp_path / "c.json"), *arguments])
    return go


def test_january_is_reviewed_and_later_months_run_alone(cli, capsys):
    assert cli(month(1), "sales_jan.csv") == run.PUBLISHED
    # February has a new name, so it is offered but not assumed.
    assert cli(month(2), "sales_feb.csv", "--approve", "auto") == run.HELD
    assert '--recipe "sales_jan"' in capsys.readouterr().out
    assert cli(month(2), "sales_feb.csv", "--recipe", "sales_jan") == run.PUBLISHED

    assert cli(month(3, refunds=3), "sales_mar.csv", "--approve", "auto") == run.PUBLISHED
    before = load_recipe("sales_jan")
    assert cli(month(4, refunds=60), "sales_apr.csv", "--approve", "auto") == run.HELD
    dearer = month(5, refunds=0)
    dearer["price"] *= 3
    assert cli(dearer, "sales_may.csv", "--approve", "auto") == run.HELD
    assert "changed sharply in: price" in capsys.readouterr().out
    # Nobody approved these, so nothing was learned from them.
    assert load_recipe("sales_jan") == before


def test_a_remembered_clear_is_carried_out(cli, tmp_path):
    recipe = approve(month(1), "sales_jan.csv", decision=CLEAR)
    save_recipe({**recipe, "series": ["sales"]})
    assert cli(month(2), "sales_feb.csv", "--approve", "auto") == run.PUBLISHED
    prices = pd.read_csv(tmp_path / "out" / "sales.csv")["price"]
    assert prices.isna().sum() == 2 and prices.min() > 0


def test_a_recipe_cannot_switch_ai_on_and_no_ai_is_not_remembered(cli, monkeypatch):
    used = []
    monkeypatch.setattr("run.run_pipeline", lambda df, config: used.append(config["llm_enabled"])
                        or run_pipeline(df, {**config, "llm_enabled": False}))
    assert cli(month(1), "sales_jan.csv", "--no-ai", llm_enabled=True) == run.PUBLISHED
    assert load_recipe("sales_jan")["use_ai"] is True
    cli(month(1), "sales_jan.csv", llm_enabled=False)
    assert used == [False, False]
