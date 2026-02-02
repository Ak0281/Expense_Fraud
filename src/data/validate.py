import pandas as pd

REQUIRED_COLUMNS = {
    "expense_id": int,
    "user_id": str,
    "amount": float,
    "category": str,
    "vendor": str,
    "expense_date": "datetime64[ns]",
    "city": str,
    "payment_mode": str
}

def validate_schema(df: pd.DataFrame):
    # 1. Column check
    missing_cols = set(REQUIRED_COLUMNS.keys()) - set(df.columns)
    if missing_cols:
        raise ValueError(f"Missing columns: {missing_cols}")

    # 2. Type check
    for col, dtype in REQUIRED_COLUMNS.items():
        try:
            if dtype == "datetime64[ns]":
                df[col] = pd.to_datetime(df[col])
            else:
                df[col] = df[col].astype(dtype)
        except Exception:
            raise TypeError(f"Column '{col}' has invalid type")

    # 3. Basic value validation
    if (df["amount"] <= 0).any():
        raise ValueError("Amount must be positive")

    return df
