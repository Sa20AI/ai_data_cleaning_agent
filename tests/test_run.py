"""The command line, run the way a person or a scheduler would."""

import json
import sqlite3

import pandas as pd
import pytest

import run
from src.connectors import load_audit_history

CLEAN = "id,dept,salary\n" + "".join(f"{i},{'HR' if i % 2 else 'hr'},{500 + i}\n" for i in range(1, 31))
FLAGGED = CLEAN + "31,HR,-5\n"


@pytest.fixture
def project(tmp_path, monkeypatch):
    """A settings file in its own folder, run from somewhere else."""
    folder, elsewhere = tmp_path / "project", tmp_path / "elsewhere"
    folder.mkdir(), elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)

    def make(data=CLEAN, **changes):
        (folder / "staff.csv").write_text(data, encoding="utf-8")
        config = {"source": {"type": "csv", "path": "staff.csv"}, "output_dir": "out",
                  "table_name": "staff", "llm_enabled": False, **changes}
        path = folder / "my_settings.json"
        path.write_text(json.dumps(config), encoding="utf-8")
        return ["--config", str(path)], folder / "out"
    return make


def test_auto_publishes_a_file_with_nothing_unusual(project):
    arguments, out = project()
    assert run.main([*arguments, "--approve", "auto"]) == run.PUBLISHED
    assert len(pd.read_csv(out / "staff.csv")) == 30
    assert (out / "staff_changes.csv").exists() and (out / "staff.parquet").exists()
    assert not (out / "staff_pending_review.csv").exists()

    record = load_audit_history().iloc[-1]
    assert record["dataset_name"] == "staff.csv"
    # Nobody looked at it, so the history must not say that somebody did.
    assert "Not reviewed" in record["human_approval_status"]
    report = json.loads((out / "staff_report.json").read_text(encoding="utf-8"))
    assert report["human_approval"]["approved"] is False


def test_auto_holds_a_file_with_flagged_values(project):
    arguments, out = project(FLAGGED)
    assert run.main([*arguments, "--approve", "auto"]) == run.HELD
    assert not (out / "staff.csv").exists()
    queue = pd.read_csv(out / "staff_review_queue.csv")
    assert queue["value"].tolist() == [-5] and queue["data_id"].tolist() == [31]


def test_always_publishes_and_never_does_not(project):
    arguments, out = project(FLAGGED)
    assert run.main([*arguments, "--approve", "never"]) == run.HELD
    assert not (out / "staff.csv").exists()
    assert run.main([*arguments, "--approve", "always"]) == run.PUBLISHED
    assert (out / "staff.csv").exists()


def test_ask_does_not_wait_when_nobody_is_there(project, monkeypatch):
    arguments, out = project()
    monkeypatch.setattr("sys.stdin", None)
    assert run.main(arguments) == run.HELD
    assert not (out / "staff.csv").exists()


def test_ask_copes_when_windows_wrongly_reports_a_keyboard(project, monkeypatch):
    def no_keyboard(_):
        raise EOFError

    arguments, _ = project()
    monkeypatch.setattr("sys.stdin", type("Terminal", (), {"isatty": lambda self: True})())
    monkeypatch.setattr("builtins.input", no_keyboard)
    assert run.main(arguments) == run.HELD


@pytest.mark.parametrize("answers, code", [(["maybe", "yes"], run.PUBLISHED), (["no"], run.HELD)])
def test_ask_follows_the_answer(project, monkeypatch, answers, code):
    arguments, out = project()
    monkeypatch.setattr("sys.stdin", type("Terminal", (), {"isatty": lambda self: True})())
    monkeypatch.setattr("builtins.input", lambda _: answers.pop(0))
    assert run.main(arguments) == code
    assert (out / "staff.csv").exists() == (code == run.PUBLISHED)


def test_problems_are_reported_without_a_traceback(project, tmp_path, capsys):
    assert run.main(["--config", str(tmp_path / "nothing.json")]) == run.FAILED
    arguments, _ = project(source={"type": "csv", "path": "gone.csv"})
    assert run.main(arguments) == run.FAILED
    arguments, _ = project(source={"path": "staff.csv"})
    assert run.main(arguments) == run.FAILED
    errors = capsys.readouterr().err
    assert "nothing.json" in errors and "gone.csv" in errors and '"type"' in errors


def test_database_source(project, tmp_path):
    with sqlite3.connect(tmp_path / "shop.db") as database:
        pd.DataFrame({"id": range(20), "city": ["Pune", "pune"] * 10}).to_sql("t", database, index=False)
    database.close()
    arguments, out = project(source={
        "type": "sql", "url": f"sqlite:///{(tmp_path / 'shop.db').as_posix()}", "query": "SELECT * FROM t",
    })
    assert run.main([*arguments, "--approve", "auto"]) == run.PUBLISHED
    assert pd.read_csv(out / "staff.csv")["city"].nunique() == 1
