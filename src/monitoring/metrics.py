import pandas as pd

def select_numeric_features(df: pd.DataFrame) -> pd.DataFrame:
    numeric_df = df.select_dtypes(include=["int64", "float64"]).copy()

    # Remove identifiers
    for col in ["expense_id"]:
        if col in numeric_df.columns:
            numeric_df.drop(columns=[col], inplace=True)

    return numeric_df
