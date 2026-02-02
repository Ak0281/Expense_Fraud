import os
import joblib
import pandas as pd
import numpy as np

MODEL_DIR = "models"
DATA_PATH = "data/processed/expense_features.csv"

def load_latest_model():
    models = [f for f in os.listdir(MODEL_DIR) if f.endswith(".pkl")]
    if not models:
        raise FileNotFoundError("No trained models found")

    latest_model = sorted(models)[-1]
    model_path = os.path.join(MODEL_DIR, latest_model)

    print(f"Loading model: {model_path}")
    return joblib.load(model_path)


def score_expenses(df: pd.DataFrame, model):
    # Align columns to training schema
    trained_features = model.feature_names_in_

    # Keep only required columns
    aligned = df.copy()

    for col in trained_features:
        if col not in aligned.columns:
            aligned[col] = 0.0  # safe default

    aligned = aligned[trained_features]

    raw_scores = -model.decision_function(aligned)

    min_s, max_s = raw_scores.min(), raw_scores.max()
    risk_scores = 100 * (raw_scores - min_s) / (max_s - min_s + 1e-9)

    df["risk_score"] = risk_scores
    df["is_suspicious"] = risk_scores >= pd.Series(risk_scores).quantile(0.95)

    return df



if __name__ == "__main__":
    df = pd.read_csv(DATA_PATH)
    model = load_latest_model()

    scored_df = score_expenses(df, model)

    print(scored_df[[
        "expense_id",
        "amount",
        "risk_score",
        "is_suspicious"
    ]].sort_values("risk_score", ascending=False).head())
