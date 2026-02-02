import pandas as pd
import os
from src.data.load import load_expense_data

RAW_PATH = "data/raw/expenses.csv"
GRAPH_FEATURES_PATH = "graphs/graph_features/node_graph_features.csv"
OUT_DIR = "data/processed"

def build_feature_store():
    os.makedirs(OUT_DIR, exist_ok=True)

    # Load base expense data
    df = load_expense_data(RAW_PATH)

    # Load graph features
    graph_df = pd.read_csv(GRAPH_FEATURES_PATH)

    # Split graph features by node type
    user_features = graph_df[graph_df["node_type"] == "user"].copy()
    vendor_features = graph_df[graph_df["node_type"] == "vendor"].copy()
    expense_features = graph_df[graph_df["node_type"] == "expense"].copy()

    # Clean node IDs
    user_features["user_id"] = user_features["node"].str.replace("user:", "")
    vendor_features["vendor"] = vendor_features["node"].str.replace("vendor:", "")
    expense_features["expense_id"] = expense_features["node"].str.replace("expense:", "").astype(int)

    # Prefix columns
    user_features = user_features.add_prefix("user_")
    vendor_features = vendor_features.add_prefix("vendor_")
    expense_features = expense_features.add_prefix("expense_")

    # Merge features
    df = df.merge(
        user_features,
        left_on="user_id",
        right_on="user_user_id",
        how="left"
    )

    df = df.merge(
        vendor_features,
        left_on="vendor",
        right_on="vendor_vendor",
        how="left"
    )

    df = df.merge(
        expense_features,
        left_on="expense_id",
        right_on="expense_expense_id",
        how="left"
    )

    # Drop redundant columns
    drop_cols = [c for c in df.columns if c.endswith("_node")]
    df.drop(columns=drop_cols, inplace=True, errors="ignore")

    out_path = f"{OUT_DIR}/expense_features.csv"
    df.to_csv(out_path, index=False)

    print(f"Feature store created at {out_path}")
    return df


if __name__ == "__main__":
    features = build_feature_store()
    print(features.head())
