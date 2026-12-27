
import json
from pathlib import Path

import pytest

from src.feedback import (
    save_feedback,
    load_feedback,
    get_feedback_summary,
)


def test_save_feedback(tmp_path: Path):
    feedback_file = tmp_path / "feedback.jsonl"

    record = save_feedback(
        dataset_name="cafe_sales",
        column_name="Quantity",
        recommendation="Replace negative values with null.",
        helpful=True,
        comments="This recommendation was useful.",
        feedback_file=feedback_file,
    )

    assert record["dataset_name"] == "cafe_sales"
    assert record["column_name"] == "Quantity"
    assert record["helpful"] is True
    assert feedback_file.exists()


def test_load_feedback(tmp_path: Path):
    feedback_file = tmp_path / "feedback.jsonl"

    save_feedback(
        dataset_name="cafe_sales",
        column_name="Quantity",
        recommendation="Check negative values.",
        helpful=True,
        feedback_file=feedback_file,
    )

    records = load_feedback(feedback_file)

    assert len(records) == 1
    assert records[0]["column_name"] == "Quantity"


def test_load_feedback_when_file_does_not_exist(tmp_path: Path):
    feedback_file = tmp_path / "missing.jsonl"

    records = load_feedback(feedback_file)

    assert records == []


def test_feedback_summary(tmp_path: Path):
    feedback_file = tmp_path / "feedback.jsonl"

    save_feedback(
        dataset_name="cafe_sales",
        column_name="Quantity",
        recommendation="Check negative values.",
        helpful=True,
        feedback_file=feedback_file,
    )

    save_feedback(
        dataset_name="cafe_sales",
        column_name="Price",
        recommendation="Check unusual prices.",
        helpful=False,
        comments="This was not appropriate.",
        feedback_file=feedback_file,
    )

    summary = get_feedback_summary(feedback_file)

    assert summary["total_feedback"] == 2
    assert summary["helpful_count"] == 1
    assert summary["not_helpful_count"] == 1
    assert summary["helpful_percentage"] == 50.0


def test_save_feedback_rejects_empty_dataset_name(tmp_path: Path):
    with pytest.raises(ValueError):
        save_feedback(
            dataset_name="",
            column_name="Quantity",
            recommendation="Check values.",
            helpful=True,
            feedback_file=tmp_path / "feedback.jsonl",
        )


def test_save_feedback_rejects_non_boolean_helpful_value(tmp_path: Path):
    with pytest.raises(ValueError):
        save_feedback(
            dataset_name="cafe_sales",
            column_name="Quantity",
            recommendation="Check values.",
            helpful="yes",
            feedback_file=tmp_path / "feedback.jsonl",
        )


def test_load_feedback_rejects_invalid_json(tmp_path: Path):
    feedback_file = tmp_path / "feedback.jsonl"
    feedback_file.write_text("{invalid json}\n", encoding="utf-8")

    with pytest.raises(ValueError):
        load_feedback(feedback_file)


def test_load_feedback_rejects_non_object_record(tmp_path: Path):
    feedback_file = tmp_path / "feedback.jsonl"
    feedback_file.write_text(
        json.dumps(["invalid", "record"]) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        load_feedback(feedback_file)
