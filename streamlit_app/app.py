import sys
import os
import json

# --------------------------------------------------
# Add project root to PYTHONPATH (Streamlit-safe)
# --------------------------------------------------
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.metrics import classification_report

from src.data.adapters import adapt_credit_card_dataset
from src.ml.predict import load_latest_model, score_expenses
from src.active_learning.feedback import save_feedback

# --------------------------------------------------
# Config
# --------------------------------------------------
DRIFT_REPORT_PATH = "experiments/drift_reports/psi_drift_report.csv"
LABEL_PATH = "data/labels/expense_labels.jsonl"

st.set_page_config(page_title="Expense Fraud Detection", layout="wide")

st.title("💳 Expense Fraud Detection System")
st.write(
    "Upload a dataset → detect suspicious expenses → visualize risk → "
    "collect analyst feedback → monitor drift"
)

# ==================================================
# SECTION 1: Upload Data
# ==================================================
st.header("1️⃣ Upload Expense Data")

uploaded_file = st.file_uploader("Upload expense CSV", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file)
    st.success("File uploaded successfully")
    st.dataframe(df.head())

# ==================================================
# SECTION 2: Fraud Detection
# ==================================================
st.header("2️⃣ Fraud Risk Scoring")

if uploaded_file and st.button("Run Fraud Detection"):
    model = load_latest_model()

    # Detect credit card dataset
    if "V1" in df.columns and "Amount" in df.columns:
        st.info("Credit Card dataset detected — adapting features")
        df_for_scoring = adapt_credit_card_dataset(df)
    else:
        df_for_scoring = df.copy()

    scored_df = score_expenses(df_for_scoring, model)

    # Persist results across reruns
    st.session_state["scored_df"] = scored_df

# ==================================================
# SECTION 2A: Visual Analytics
# ==================================================
if "scored_df" in st.session_state:
    scored_df = st.session_state["scored_df"]

    st.subheader("📊 Fraud Overview")

    fraud_summary = scored_df["is_suspicious"].value_counts().reset_index()
    fraud_summary.columns = ["Status", "Count"]
    fraud_summary["Status"] = fraud_summary["Status"].map(
        {True: "Suspicious", False: "Normal"}
    )

    fig_pie = px.pie(
        fraud_summary,
        names="Status",
        values="Count",
        color="Status",
        color_discrete_map={
            "Suspicious": "#EF553B",  # red
            "Normal": "#00CC96"       # green
        },
        title="Fraud vs Normal Expenses",
        hole=0.4
    )

    st.plotly_chart(fig_pie, use_container_width=True)


    st.subheader("📈 Risk Score Distribution")

    fig_hist = px.histogram(
        scored_df,
        x="risk_score",
        nbins=30,
        title="Distribution of Fraud Risk Scores",
        color_discrete_sequence=["#636EFA"]
    )

    fig_hist.update_layout(
        xaxis_title="Risk Score",
        yaxis_title="Number of Expenses"
    )

    st.plotly_chart(fig_hist, use_container_width=True)


    if "amount" in scored_df.columns:
        st.subheader("💰 Amount vs Fraud Risk")

        fig_scatter = px.scatter(
            scored_df,
            x="amount",
            y="risk_score",
            color="is_suspicious",
            color_discrete_map={
                True: "#EF553B",
                False: "#00CC96"
            },
            title="Transaction Amount vs Fraud Risk",
            labels={
                "is_suspicious": "Flagged as Fraud"
            }
        )

        st.plotly_chart(fig_scatter, use_container_width=True)


    st.subheader("🚨 High-Risk Expenses")
    st.dataframe(
        scored_df[scored_df["is_suspicious"]]
        .sort_values("risk_score", ascending=False)
    )

# ==================================================
# SECTION 3: Analyst Feedback (Active Learning)
# ==================================================
st.header("3️⃣ Analyst Feedback (Active Learning)")

if "scored_df" in st.session_state:
    suspicious_df = st.session_state["scored_df"][
        st.session_state["scored_df"]["is_suspicious"]
    ]

    if not suspicious_df.empty:
        expense_id = st.selectbox(
            "Select Expense ID",
            suspicious_df["expense_id"].tolist()
        )

        label = st.radio(
            "Label this expense",
            ["Fraud", "Not Fraud"]
        )

        comment = st.text_input("Optional comment")
        if st.button("Save Feedback"):
            save_feedback(
                expense_id=int(expense_id),
                label=1 if label == "Fraud" else 0,
                comment=comment
            )
            st.success("✅ Feedback saved successfully")
    else:
        st.info("No suspicious expenses to label yet.")
else:
    st.info("Run fraud detection first to enable feedback.")

# ==================================================
# SECTION 3A: Model Performance (If Labels Exist)
# ==================================================
st.header("🧪 Model Performance (If Labels Available)")

if os.path.exists(LABEL_PATH) and "scored_df" in st.session_state:
    labels = []
    with open(LABEL_PATH) as f:
        for line in f:
            labels.append(json.loads(line))

    label_df = pd.DataFrame(labels)

    eval_df = st.session_state["scored_df"].merge(
        label_df,
        on="expense_id",
        how="inner"
    )

    if not eval_df.empty:
        report = classification_report(
            eval_df["label"],
            eval_df["is_suspicious"].astype(int),
            output_dict=True
        )
        st.dataframe(pd.DataFrame(report).transpose())
    else:
        st.info("Not enough labeled data yet for evaluation.")
else:
    st.info("No labels available yet.")

# ==================================================
# SECTION 4: Concept Drift Monitoring
# ==================================================
st.header("4️⃣ Concept Drift Monitoring")

if os.path.exists(DRIFT_REPORT_PATH):
    drift_df = pd.read_csv(DRIFT_REPORT_PATH)

    st.subheader("PSI Drift Report")
    st.dataframe(drift_df)

else:
    st.warning("No drift report found. Run drift detection first.")

st.subheader("📉 Concept Drift (PSI Scores)")

fig_drift = px.bar(
    drift_df,
    x="feature",
    y="psi",
    color="drift_level",
    color_discrete_map={
        "no_drift": "#00CC96",
        "moderate_drift": "#FFA15A",
        "significant_drift": "#EF553B"
    },
    title="Feature-wise Drift Severity"
)

st.plotly_chart(fig_drift, use_container_width=True)

