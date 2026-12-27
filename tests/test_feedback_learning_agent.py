
import pytest

from src.feedback import save_feedback
from src.feedback_learning_agent import analyze_feedback


def test_analyze_feedback_with_no_records(tmp_path):
    feedback_file = tmp_path / "feedback.jsonl"

    result = analyze_feedback(feedback_file)

    assert result["total_feedback"] == 0
    assert result["helpful_count"] == 0
    assert result["not_helpful_count"] == 0
    assert result["status"] == "No Feedback Available"
    assert result["patterns"] == []


def test_analyze_feedback_summary(tmp_path):
    feedback_file = tmp_path / "feedback.jsonl"

    save_feedback(
        "cafe_sales",
        "Quantity",
        "Check negative values.",
        True,
        feedback_file=feedback_file,
    )

    save_feedback(
        "cafe_sales",
        "Quantity",
        "Check negative values.",
        False,
        feedback_file=feedback_file,
    )

    result = analyze_feedback(feedback_file)

    assert result["total_feedback"] == 2
    assert result["helpful_count"] == 1
    assert result["not_helpful_count"] == 1
    assert result["helpful_percentage"] == 50.0


def test_identifies_recommendation_needing_improvement(tmp_path):
    feedback_file = tmp_path / "feedback.jsonl"

    for helpful in [False, False, True]:
        save_feedback(
            "cafe_sales",
            "Quantity",
            "Replace negative values.",
            helpful,
            feedback_file=feedback_file,
        )

    result = analyze_feedback(feedback_file)

    assert len(result["patterns"]) == 1
    assert result["patterns"][0]["finding"] == "Needs Improvement"
    assert result["patterns"][0]["not_helpful_percentage"] == pytest.approx(
        66.67,
        abs=0.01,
    )


def test_identifies_generally_helpful_recommendation(tmp_path):
    feedback_file = tmp_path / "feedback.jsonl"

    for helpful in [True, True, False]:
        save_feedback(
            "cafe_sales",
            "Price",
            "Review unusual prices.",
            helpful,
            feedback_file=feedback_file,
        )

    result = analyze_feedback(feedback_file)

    assert result["patterns"][0]["finding"] == "Generally Helpful"


def test_ignores_patterns_below_minimum_feedback(tmp_path):
    feedback_file = tmp_path / "feedback.jsonl"

    save_feedback(
        "cafe_sales",
        "Quantity",
        "Check negative values.",
        False,
        feedback_file=feedback_file,
    )

    result = analyze_feedback(
        feedback_file,
        minimum_feedback=2,
    )

    assert result["patterns"] == []
    assert result["column_insights"][0]["column"] == "Quantity"


def test_groups_feedback_by_column(tmp_path):
    feedback_file = tmp_path / "feedback.jsonl"

    save_feedback(
        "cafe_sales",
        "Quantity",
        "Check negative values.",
        True,
        feedback_file=feedback_file,
    )

    save_feedback(
        "cafe_sales",
        "Quantity",
        "Check negative values.",
        False,
        feedback_file=feedback_file,
    )

    save_feedback(
        "cafe_sales",
        "Price",
        "Check unusual prices.",
        True,
        feedback_file=feedback_file,
    )

    result = analyze_feedback(feedback_file)

    assert len(result["column_insights"]) == 2

    quantity = next(
        item for item in result["column_insights"]
        if item["column"] == "Quantity"
    )

    assert quantity["total_feedback"] == 2
    assert quantity["helpful_count"] == 1
    assert quantity["not_helpful_count"] == 1


def test_rejects_invalid_minimum_feedback(tmp_path):
    with pytest.raises(ValueError):
        analyze_feedback(
            tmp_path / "feedback.jsonl",
            minimum_feedback=0,
        )


def test_rejects_invalid_negative_feedback_threshold(tmp_path):
    with pytest.raises(ValueError):
        analyze_feedback(
            tmp_path / "feedback.jsonl",
            negative_feedback_threshold=101,
        )


def test_rejects_non_numeric_threshold(tmp_path):
    with pytest.raises(ValueError):
        analyze_feedback(
            tmp_path / "feedback.jsonl",
            negative_feedback_threshold="high",
        )


def test_analysis_status_completed(tmp_path):
    feedback_file = tmp_path / "feedback.jsonl"

    save_feedback(
        "cafe_sales",
        "Quantity",
        "Check negative values.",
        True,
        feedback_file=feedback_file,
    )

    result = analyze_feedback(feedback_file)

    assert result["status"] == "Analysis Completed"
    assert len(result["learning_insights"]) > 0
