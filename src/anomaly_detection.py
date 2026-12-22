
import pandas as pd


def detect_anomalies(df):

    results = []

    # Columns to inspect
    numeric_columns = [
        "quantity",
        "price_per_unit",
        "total_spent"
    ]

    for col in numeric_columns:

        if col not in df.columns:
            continue

        values = pd.to_numeric(df[col], errors="coerce")

        # Negative value detection
        negative_rows = values < 0

        for idx in df.index[negative_rows]:
            results.append({
                "row": int(idx),
                "column": col,
                "value": float(values.loc[idx]),
                "reason": "Negative value detected",
                "severity": "High"
            })

        # IQR outlier detection
        valid = values.dropna()

        if len(valid) < 4:
            continue

        q1 = valid.quantile(0.25)
        q3 = valid.quantile(0.75)

        iqr = q3 - q1

        if iqr == 0:
            continue

        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr

        outliers = (
            (values < lower_bound) |
            (values > upper_bound)
        )

        for idx in df.index[outliers.fillna(False)]:

            # Avoid reporting the same negative value twice
            if values.loc[idx] < 0:
                continue

            results.append({
                "row": int(idx),
                "column": col,
                "value": float(values.loc[idx]),
                "reason": "Statistical outlier detected",
                "severity": "Medium"
            })

    # Financial consistency check
    required = [
        "quantity",
        "price_per_unit",
        "total_spent"
    ]

    if all(col in df.columns for col in required):

        quantity = pd.to_numeric(
            df["quantity"], errors="coerce"
        )

        price = pd.to_numeric(
            df["price_per_unit"], errors="coerce"
        )

        total = pd.to_numeric(
            df["total_spent"], errors="coerce"
        )

        mismatch = (
            quantity.notna()
            & price.notna()
            & total.notna()
            & ((quantity * price - total).abs() > 0.01)
        )

        for idx in df.index[mismatch]:

            results.append({
                "row": int(idx),
                "column": "total_spent",
                "value": float(total.loc[idx]),
                "reason": "Quantity and price calculation mismatch",
                "severity": "High"
            })

    return {
        "total_anomalies": len(results),
        "anomalies": results
    }
