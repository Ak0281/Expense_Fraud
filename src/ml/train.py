import pandas as pd
import os
import json
from datetime import datetime
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from src.ml.registry import register_model

DATA_PATH = "data/processed/expense_features.csv"
RUNS_DIR = "experiments/runs"

def train_baseline_model():
    os.makedirs(RUNS_DIR, exist_ok=True)

    df = pd.read_csv(DATA_PATH)

    # Select numeric features only
    numeric_df = df.select_dtypes(include=["int64", "float64"]).copy()

    # Remove identifiers
    drop_cols = ["expense_id"]
    numeric_df.drop(columns=[c for c in drop_cols if c in numeric_df.columns], inplace=True)

    # Build pipeline
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model", IsolationForest(
            n_estimators=200,
            contamination=0.05,
            random_state=42
        ))
    ])

    pipeline.fit(numeric_df)

    # Experiment metadata
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    metadata = {
        "run_id": run_id,
        "model": "IsolationForest",
        "n_estimators": 200,
        "contamination": 0.05,
        "num_features": numeric_df.shape[1],
        "rows": numeric_df.shape[0],
        "timestamp": run_id
    }

    # Save experiment run
    run_path = f"{RUNS_DIR}/run_{run_id}.json"
    with open(run_path, "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"Experiment logged at {run_path}")

    # Register model
    register_model(pipeline, metadata)


if __name__ == "__main__":
    train_baseline_model()
