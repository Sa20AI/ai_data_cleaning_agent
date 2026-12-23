
import pandas as pd

from src.anomaly_detection import detect_anomalies


def test_detect_negative_values():
    df = pd.DataFrame({
        "quantity": [2, -5, 3, 4],
        "price_per_unit": [10, 20, 30, 40],
        "total_spent": [20, 100, 90, 160]
    })

    result = detect_anomalies(df)

    negative_anomalies = [
        item for item in result["anomalies"]
        if item["reason"] == "Negative value detected"
    ]

    assert len(negative_anomalies) == 1
    assert negative_anomalies[0]["column"] == "quantity"
    assert negative_anomalies[0]["value"] == -5


def test_detect_calculation_mismatch():
    df = pd.DataFrame({
        "quantity": [2, 3, 4, 5],
        "price_per_unit": [10, 10, 10, 10],
        "total_spent": [20, 30, 100, 50]
    })

    result = detect_anomalies(df)

    mismatches = [
        item for item in result["anomalies"]
        if item["reason"] == "Quantity and price calculation mismatch"
    ]

    assert len(mismatches) == 1
    assert mismatches[0]["row"] == 2
    assert mismatches[0]["value"] == 100


def test_anomaly_count_matches_results():
    df = pd.DataFrame({
        "quantity": [2, -1, 3, 4],
        "price_per_unit": [10, 20, 30, 40],
        "total_spent": [20, 20, 90, 160]
    })

    result = detect_anomalies(df)

    assert result["total_anomalies"] == len(result["anomalies"])


def test_no_anomalies_in_clean_data():
    df = pd.DataFrame({
        "quantity": [2, 3, 4, 5],
        "price_per_unit": [10, 10, 10, 10],
        "total_spent": [20, 30, 40, 50]
    })

    result = detect_anomalies(df)

    assert result["total_anomalies"] == 0
    assert result["anomalies"] == []
