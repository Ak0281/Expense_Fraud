import pandas as pd
from src.data.validate import validate_schema

def load_expense_data(path: str) -> pd.DataFrame:
    print(f"Loading data from {path}")

    df = pd.read_csv(path)

    print("Validating schema...")
    df = validate_schema(df)

    print("Data loaded and validated successfully")
    return df


if __name__ == "__main__":
    df = load_expense_data("data/raw/expenses.csv")
    print(df.head())
