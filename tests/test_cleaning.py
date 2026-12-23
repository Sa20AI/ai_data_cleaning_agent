
import pandas as pd

from src.cleaning import apply_cleaning_plan


def test_cleaning():
    df = pd.DataFrame({
        "Customer Name ": [" Alice ", "Bob", " Alice "],
        "Amount($)": ["10", "20", "10"]
    })

    plan = {
        "normalize_column_names": True,
        "normalize_text": True,
        "collapse_whitespace": True,
        "standardize_missing_values": True,
        "drop_exact_duplicates": True,
        "numeric_columns": ["amount"],
        "date_columns": [],
        "category_mappings": {},
        "missing_strategies": {}
    }

    result = apply_cleaning_plan(df, plan)

    # Check column names
    assert list(result.columns) == ["customer_name", "amount"]

    # Check duplicate removal
    assert len(result) == 2

    # Check text cleaning
    assert result.iloc[0]["customer_name"] == "Alice"

    # Check numeric conversion
    assert pd.api.types.is_numeric_dtype(result["amount"])

    # Check numeric values
    assert result["amount"].tolist() == [10, 20]
