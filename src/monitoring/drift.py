import os
import numpy as np
import pandas as pd

REF_DATA_PATH = "data/processed/expense_features.csv"
OUT_DIR = "experiments/drift_reports"


def calculate_psi(expected, actual, bins=10):
    """
    Population Stability Index (PSI)
    """
    expected = expected.dropna()
    actual = actual.dropna()

    breakpoints = np.percentile(expected, np.linspace(0, 100, bins + 1))
    expected_bins = np.histogram(expected, bins=breakpoints)[0] / len(expected)
    actual_bins = np.histogram(actual, bins=breakpoints)[0] / len(actual)

    psi = np.sum(
        (actual_bins - expected_bins)
        * np.log((actual_bins + 1e-6) / (expected_bins + 1e-6))
    )
    return psi


def run_drift_detection():
    os.makedirs(OUT_DIR, exist_ok=True)

    ref_df = pd.read_csv(REF_DATA_PATH)
    cur_df = pd.read_csv(REF_DATA_PATH)

    # Simulate drift
    if "amount" in cur_df.columns:
        cur_df["amount"] *= 1.5

    numeric_cols = ref_df.select_dtypes(include=["int64", "float64"]).columns
    numeric_cols = [c for c in numeric_cols if c != "expense_id"]

    drift_results = []

    for col in numeric_cols:
        psi_value = calculate_psi(ref_df[col], cur_df[col])
        drift_results.append({
            "feature": col,
            "psi": psi_value,
            "drift_level": (
                "no_drift" if psi_value < 0.1 else
                "moderate_drift" if psi_value < 0.25 else
                "significant_drift"
            )
        })

    drift_df = pd.DataFrame(drift_results)
    out_path = f"{OUT_DIR}/psi_drift_report.csv"
    drift_df.to_csv(out_path, index=False)

    print(f"PSI drift report saved to {out_path}")
    print(drift_df)


if __name__ == "__main__":
    run_drift_detection()
