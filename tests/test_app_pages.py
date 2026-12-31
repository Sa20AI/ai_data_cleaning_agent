"""Runs the real pages without a browser."""

from pathlib import Path
from unittest.mock import patch

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
PAGES = [
    "app_pages/0_Overview.py", "app_pages/1_Quick_Clean.py", "app_pages/2_Data_Quality.py",
    "app_pages/3_AI_Insights.py", "app_pages/4_Review_Approval.py", "app_pages/5_Monitoring.py",
    "app_pages/6_Audit_History.py", "app_pages/7_Recipes.py",
]
MESSY = (
    "id,name,dept,salary,hired\n"
    + "\n".join(f"{i},Person {i},{'HR' if i % 2 else 'hr'},{50000 + i * 100},2024-01-{i % 28 + 1:02d}"
                for i in range(1, 41))
    + "\n,,,,\n41,Person 41,HR,-5,2024-02-30\n"
).encode()


@pytest.fixture
def app():
    return AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()


def numbers(at):
    return {m.label: m.value for m in at.metric}


def clean(at, data=MESSY, name="staff.csv"):
    at.switch_page("app_pages/1_Quick_Clean.py").run()
    at.file_uploader[0].upload(name, data).run()
    next(b for b in at.button if b.label == "Clean data").click().run()
    assert not at.exception and not at.error
    return at


@pytest.mark.parametrize("page", PAGES)
def test_every_page_opens_before_any_file_is_cleaned(app, page):
    assert not app.switch_page(page).run().exception


def test_cleaning_shows_numbers_and_short_tables(app):
    at = clean(app)
    assert at.session_state["result"]["status"] == "passed"
    assert numbers(at)["Rows kept"] == "41"
    assert all(len(d.value) <= 10 for d in at.dataframe)


@pytest.mark.parametrize("page", PAGES)
def test_no_page_lists_more_than_ten_rows_after_a_run(app, page):
    at = clean(app).switch_page(page).run()
    assert not at.exception
    assert all(len(d.value) <= 10 for d in at.dataframe)
    assert len(at.expander) == 0


def test_same_name_with_new_contents_discards_the_old_result(app):
    at = clean(app)
    at.file_uploader[0].clear() if hasattr(at.file_uploader[0], "clear") else None
    at.file_uploader[0].upload("staff.csv", MESSY + b"42,Person 42,HR,60000,2024-03-01\n").run()
    assert at.session_state["result"] is None


def test_review_decision_changes_the_published_data(app, tmp_path):
    at = clean(app)
    assert not any(b.label == "Approve and publish" for b in at.button)
    groups = at.session_state["groups"].copy()
    assert "Negative value detected" in groups["reason"].tolist()
    groups["decision"] = "Remove rows"
    at.session_state["groups"] = groups
    at.run()
    with patch("src.connectors.save_outputs", return_value={"csv": str(tmp_path)}):
        next(b for b in at.button if b.label == "Approve and publish").click().run()
    assert not at.exception and not at.error
    assert at.session_state["published"]
    assert (at.session_state["final_df"]["salary"] >= 0).all()
    assert len(at.session_state["final_df"]) == 40


def test_keep_all_unblocks_publishing(app):
    at = clean(app).switch_page("app_pages/4_Review_Approval.py").run()
    next(b for b in at.button if b.label == "Keep all").click().run()
    assert not at.exception
    assert (at.session_state["groups"]["decision"] == "Keep").all()


def test_ai_failure_is_shown_to_the_user(app, monkeypatch):
    class RateLimitError(Exception):
        pass

    monkeypatch.setenv("GROQ_API_KEY", "test")
    with patch("src.ai_advisor._ask_model", side_effect=RateLimitError("insufficient_quota")):
        at = clean(app)
    assert any("usage limit" in w.value for w in at.warning)


def test_flagged_contact_details_are_not_sent_to_the_ai(app):
    rows = "".join(f"p{i}@example.com,{i}\n" for i in range(30))
    at = clean(app, f"email,quantity\n{rows}broken@secret,-5\n".encode(), "people.csv")
    at.switch_page("app_pages/4_Review_Approval.py").run()
    assert {"email", "quantity"} <= set(at.session_state["groups"]["column"])
    with patch("src.recommendation_agent.generate_recommendations", return_value=[]) as ask:
        next(b for b in at.button if b.label == "Ask AI about these problems").click().run()
    sent = str(ask.call_args)
    assert "broken@secret" not in sent and "-5" in sent


def test_a_database_query_can_be_cleaned(app, tmp_path):
    import sqlite3

    import pandas as pd

    database = sqlite3.connect(tmp_path / "shop.db")
    pd.DataFrame({"id": range(12), "city": ["Pune", "pune"] * 6}).to_sql("t", database, index=False)
    database.close()

    def load(query):
        at.text_input[0].set_value("shop")
        at.text_input[1].set_value(f"sqlite:///{(tmp_path / 'shop.db').as_posix()}")
        at.text_area[0].set_value(query)
        next(b for b in at.button if b.label == "Load data").click().run()

    at = app.switch_page("app_pages/1_Quick_Clean.py").run()
    at.session_state["source_choice"] = "Database"
    at.run()
    load("DROP TABLE t")
    assert "SELECT" in at.error[0].value
    load("SELECT * FROM t")
    assert not at.exception and not at.error
    next(b for b in at.button if b.label == "Clean data").click().run()
    assert not at.exception and not at.error
    assert at.session_state["cleaned_df"]["city"].nunique() == 1
    assert "sqlite" not in str(at.session_state["config"])


def test_a_web_api_can_be_loaded_and_its_token_stays_hidden(app):
    at = app.switch_page("app_pages/1_Quick_Clean.py").run()
    at.session_state["source_choice"] = "Web API"
    at.run()
    at.text_input[1].set_value("https://api.example.com/people")
    at.text_input[3].set_value("s3cret")
    with patch("src.connectors.requests.get", side_effect=OSError("bad token s3cret")) as get:
        next(b for b in at.button if b.label == "Load data").click().run()
    assert get.call_args.kwargs["headers"] == {"Authorization": "Bearer s3cret"}
    assert "***" in at.error[0].value and "s3cret" not in at.error[0].value


def staff(prefix, extra=""):
    rows = "".join(f"{prefix}{i:03d},Person {prefix}{i},{'HR' if i % 2 else 'hr'},{50000 + i * 100}\n"
                   for i in range(1, 41))
    return f"staff_id,full_name,dept,salary\n{rows}{prefix}900,Person X,HR,-5\n{extra}".encode()


def button(at, label):
    return next(b for b in at.button if b.label == label)


def test_the_second_month_needs_no_review(app, tmp_path):
    at = clean(app, staff("A"), "staff_jan.csv")
    assert not any(b.label == "Approve and publish" for b in at.button)
    at = at.switch_page("app_pages/4_Review_Approval.py").run()
    button(at, "Keep all").click().run()
    at = at.switch_page("app_pages/1_Quick_Clean.py").run()
    with patch("src.connectors.save_outputs", return_value={"csv": str(tmp_path)}):
        button(at, "Approve and publish").click().run()
    assert not at.exception and not at.error
    assert at.session_state["recipe_saved"] == "staff_jan"

    # A new name is offered the recipe, and starts using it when accepted.
    at.file_uploader[0].upload("staff_feb.csv", staff("B")).run()
    assert at.session_state["recipe_name"] is None
    button(at, "Use this recipe").click().run()
    button(at, "Clean data").click().run()
    assert not at.exception and not at.error
    assert at.session_state["groups"]["remembered"].all()
    review = at.switch_page("app_pages/4_Review_Approval.py").run()
    assert not review.exception and "Last time" in review.dataframe[0].value.columns
    at = review.switch_page("app_pages/1_Quick_Clean.py").run()
    assert at.session_state["recipe_name"] == "staff_jan"
    with patch("src.connectors.save_outputs", return_value={"csv": str(tmp_path)}):
        button(at, "Approve and publish").click().run()
    assert not at.exception and not at.error

    # From the third month it is automatic.
    at.file_uploader[0].upload("staff_mar.csv", staff("C")).run()
    assert at.session_state["recipe_name"] == "staff_jan"


def test_a_recipe_can_be_corrected_and_deleted(app):
    from src.recipes import load_recipe, load_recipes, save_recipe

    save_recipe({"name": "staff", "columns": ["id", "dept"], "corrections": {"dept": {"Slaes": "Sales"}},
                 "decisions": [{"column": "id", "reason": "Odd", "decision": "Keep", "count": 1, "rows": 9}]})
    at = app.switch_page("app_pages/7_Recipes.py").run()
    assert not at.exception and numbers(at)["Decisions"] == "1"
    button(at, "Forget these decisions").click().run()
    button(at, "Forget these corrections").click().run()
    assert not at.exception
    assert load_recipe("staff")["decisions"] == [] and load_recipe("staff")["corrections"] == {}
    assert button(at, "Delete recipe").disabled
    at.checkbox[0].check().run()
    button(at, "Delete recipe").click().run()
    assert not at.exception and load_recipes() == ([], [])
