import pandas as pd
from src.cleaning import apply_cleaning_plan


def test_cleaning():
    df = pd.DataFrame({
        "Customer Name ": [" Alice ", "Bob", " Alice "],
        "Amount($)": ["10", "20", "10"]
    })
    plan = {
        "normalize_column_names": True,
        "trim_strings": True,
        "drop_exact_duplicates": True,
        "numeric_columns": ["amount"],
        "parse_dates": [],
        "category_mappings": {}
    }
    result = apply_cleaning_plan(df, plan)
    assert list(result.columns) == ["customer_name", "amount"]
    assert len(result) == 2
    assert result.iloc[0]["customer_name"] == "Alice"
