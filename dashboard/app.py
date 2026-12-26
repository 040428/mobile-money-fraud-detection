"""
Streamlit dashboard for the AI-Powered Mobile Money Fraud Detection System.

Run from project root:
    streamlit run dashboard/app.py
"""
import sqlite3
from pathlib import Path
import pandas as pd
import numpy as np
import joblib
import streamlit as st
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="Mobile Money Fraud Detection",
    page_icon="🛡️",
    layout="wide",
)

ROOT = Path(__file__).resolve().parent.parent
DB_PATH    = ROOT / "sql" / "transactions.db"
MODEL_PATH = ROOT / "models" / "fraud_model.joblib"

def ensure_artifacts():
    """Build DB and model if they don't exist (for Streamlit Cloud / fresh clone)."""
    import sys
    sys.path.insert(0, str(ROOT))  # make `src` importable
    if not DB_PATH.exists():
        st.info("First launch: building SQLite database (~2–3 min)...")
        from src.load_to_sqlite import main as build_db
        build_db()
    if not MODEL_PATH.exists():
        st.info("First launch: training model (~1–2 min)...")
        from src.train_and_save import main as train_and_save
        train_and_save()

ensure_artifacts()

# --- Helpers ---
@st.cache_data
def run_query(sql: str):
    with sqlite3.connect(DB_PATH) as conn:
        return pd.read_sql_query(sql, conn)

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None

# --- Sidebar navigation ---
st.sidebar.title("🛡️ Fraud Detection")
page = st.sidebar.radio(
    "Page",
    ["Overview", "Analytics", "Model Performance", "Fraud Predict", "Batch Scoring"],
)

# =====================================================================
# PAGE 1 — OVERVIEW
# =====================================================================
if page == "Overview":
    st.title("Mobile Money Fraud Detection System")
    st.markdown("An end-to-end Data Science project on PaySim synthetic mobile money transactions.")

    # Key metrics (cache via SQL for speed)
    kpi = run_query("""
        SELECT
            COUNT(*) AS total_txns,
            SUM(isFraud) AS total_fraud,
            ROUND(100.0 * SUM(isFraud) / COUNT(*), 4) AS fraud_rate_pct,
            SUM(CASE WHEN isFraud=1 THEN amount ELSE 0 END) AS total_fraud_amount,
            SUM(CASE WHEN isFlaggedFraud=1 THEN 1 ELSE 0 END) AS flagged_by_system,
            SUM(CASE WHEN isFlaggedFraud=1 AND isFraud=1 THEN 1 ELSE 0 END) AS flagged_actual_fraud
        FROM transactions
    """).iloc[0]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Transactions", f"{int(kpi['total_txns']):,}")
    c2.metric("Fraud Transactions",   f"{int(kpi['total_fraud']):,}")
    c3.metric("Fraud Rate",           f"{kpi['fraud_rate_pct']}%")
    c4.metric("Total Fraud Amount",   f"${kpi['total_fraud_amount']/1e9:.2f}B")

    st.markdown("### Why this system matters")

    flag_rate = 100 * kpi["flagged_by_system"] / kpi["total_txns"]
    flag_recall = 100 * kpi["flagged_actual_fraud"] / kpi["total_fraud"]
    st.markdown(f"""
    - The **existing rule-based system** (`isFlaggedFraud`) flagged only **{int(kpi['flagged_by_system'])}**
      transactions — catching **{flag_recall:.2f}%** of known frauds.
    - The **supervised model** (Logistic Regression + SMOTE, threshold 0.13) catches
      **~60%** of frauds at ~20% precision.
    - The unsupervised layer (Isolation Forest) provides complementary detection of
      novel patterns.
    """)

    st.markdown("### Dataset")
    st.markdown(f"""
    - **Source**: PaySim — Synthetic Financial Datasets for Fraud Detection (Kaggle: ealaxi/paysim1)
    - **Rows**: {int(kpi['total_txns']):,}
    - **Fraud**: {int(kpi['total_fraud']):,} ({kpi['fraud_rate_pct']}%)
    - **Time span**: 30 days (744 hourly steps)
    - **Types with fraud**: TRANSFER, CASH_OUT only
    """)

# =====================================================================
# PAGE 2 — ANALYTICS
# =====================================================================
elif page == "Analytics":
    st.title("Transaction Analytics")

    # Fraud by type
    st.subheader("Fraud rate by transaction type")
    df_type = run_query("""
        SELECT type, COUNT(*) AS total, SUM(isFraud) AS fraud,
               ROUND(100.0 * SUM(isFraud) / COUNT(*), 4) AS fraud_rate_pct
        FROM transactions GROUP BY type ORDER BY fraud_rate_pct DESC
    """)
    st.dataframe(df_type, use_container_width=True)

    # Fraud by hour
    st.subheader("Fraud rate by hour of day")
    df_hour = run_query("""
        SELECT (step % 24) AS hour, COUNT(*) AS total,
               SUM(isFraud) AS fraud,
               ROUND(100.0 * SUM(isFraud) / COUNT(*), 4) AS fraud_rate_pct
        FROM transactions GROUP BY step % 24 ORDER BY hour
    """)
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.plot(df_hour["hour"], df_hour["fraud_rate_pct"], marker="o", color="crimson")
    ax.set_xlabel("Hour of day"); ax.set_ylabel("Fraud rate (%)")
    st.pyplot(fig)

    # Fraud by amount band
    st.subheader("Fraud by amount band")
    df_amt = run_query("""
        SELECT CASE
            WHEN amount < 1000        THEN '< 1k'
            WHEN amount < 10000       THEN '1k - 10k'
            WHEN amount < 100000      THEN '10k - 100k'
            WHEN amount < 1000000     THEN '100k - 1M'
            ELSE '>= 1M' END AS band,
            COUNT(*) AS total, SUM(isFraud) AS fraud,
            ROUND(100.0 * SUM(isFraud) / COUNT(*), 4) AS fraud_rate_pct
        FROM transactions
        GROUP BY band
        ORDER BY MIN(amount)
    """)
    st.dataframe(df_amt, use_container_width=True)

# =====================================================================
# PAGE 3 — MODEL PERFORMANCE
# =====================================================================
elif page == "Model Performance":
    st.title("Model Performance")

    st.markdown("""
    **Final model**: Logistic Regression + SMOTE (train-only, sampling_strategy=0.1)
    with the 13-feature set from Phase 5.

    **Chosen operating point**: threshold = 0.13, delivering
    recall ≈ 0.60 and precision ≈ 0.20 on the test set.
    """)

    # Static table from Phase 6/7 — you can also compute live if you want
    perf = pd.DataFrame({
        "Metric":     ["ROC-AUC", "PR-AUC", "Precision (t=0.13)", "Recall (t=0.13)", "F1 (t=0.13)"],
        "Value":      [0.9441, 0.4107, 0.203, 0.600, 0.303],
    })
    st.dataframe(perf, use_container_width=True, hide_index=True)

    st.markdown("""
    ### Why Logistic Regression (not the tree models)?
    Tree models (Random Forest, HGB) scored **ROC-AUC 0.999** — too good.
    Investigation showed this was a **PaySim artifact**: fraud transactions
    set `amount ≈ oldbalanceOrg` (drain-the-account signature), which trees
    can exploit with a single split.

    Logistic Regression's **0.944** is the honest estimate of real-signal
    performance on this dataset. We report both, with the tree score as an
    upper bound under artifact and LR as the realistic number.
    """)

# =====================================================================
# PAGE 4 — FRAUD PREDICT
# =====================================================================
elif page == "Fraud Predict":
    st.title("Fraud Prediction — Enter a Transaction")
    st.markdown("Fill in the transaction details below. The model will output a fraud risk score.")

    model = load_model()
    if model is None:
        st.error("Model not found. Run `python -m src.train_and_save` from project root first.")
        st.stop()

    pipe = model["pipeline"]
    feature_cols = model["feature_columns"]

    with st.form("predict"):
        c1, c2 = st.columns(2)
        with c1:
            tx_type = st.selectbox("Transaction type", ["TRANSFER", "CASH_OUT"])
            amount  = st.number_input("Amount", min_value=0.0, value=100_000.0)
            oldbal_org  = st.number_input("Sender balance before", min_value=0.0, value=500_000.0)
            oldbal_dest = st.number_input("Recipient balance before", min_value=0.0, value=10_000.0)
        with c2:
            step    = st.number_input("Step (hour, 0-743)", min_value=0, max_value=743, value=200)
            orig_cnt = st.number_input("Sender prior txn count", min_value=0, value=0)
            dest_cnt = st.number_input("Recipient prior txn count", min_value=0, value=5)
        submitted = st.form_submit_button("Predict")

    if submitted:
        # Derive engineered features
        row = {
            "step": step,
            "amount": amount,
            "oldbalanceOrg": oldbal_org,
            "oldbalanceDest": oldbal_dest,
            "org_balance_after_expected": oldbal_org - amount,
            "drain_ratio": amount / (oldbal_org + 1),
            "amount_over_dest_bal": amount / (oldbal_dest + 1),
            "hour_of_day": step % 24,
            "day": step // 24,
            "orig_tx_count_prior": orig_cnt,
            "dest_tx_count_prior": dest_cnt,
            "type_CASH_OUT": 1 if tx_type == "CASH_OUT" else 0,
            "type_TRANSFER": 1 if tx_type == "TRANSFER" else 0,
        }
        # Reorder to match training columns
        X_input = pd.DataFrame([row])[feature_cols]

        proba = pipe.predict_proba(X_input)[0, 1]
        threshold = 0.13
        flag = proba >= threshold

        col1, col2 = st.columns(2)
        col1.metric("Fraud Probability", f"{proba:.4f}")
        col2.metric("Decision @ t=0.13", "⚠️ FLAG" if flag else "✓ LEGIT")

        if flag:
            st.warning(f"Model flags this transaction as **suspicious** (p={proba:.3f} ≥ {threshold}).")
        else:
            st.success(f"Model classifies this transaction as **legitimate** (p={proba:.3f} < {threshold}).")

        st.markdown("---")
        st.markdown("""
        **Reminder**: a risk score is a model estimate, not proof of fraud.
        Consequential action (blocking, account freeze) should be preceded by human review.
        """)

# =====================================================================
# PAGE 5 — BATCH SCORING
# =====================================================================
elif page == "Batch Scoring":
    st.title("Batch Scoring — Upload Transaction Data")
    st.markdown("""
    Upload a CSV with the PaySim schema (11 columns:
    `step`, `type`, `amount`, `nameOrig`, `oldbalanceOrg`, `newbalanceOrig`,
    `nameDest`, `oldbalanceDest`, `newbalanceDest`, `isFraud`, `isFlaggedFraud`)
    and get a fraud probability per row.

    This tool scores data that matches the **PaySim schema**. If your data
    has different columns or a different fraud pattern, the model's results
    are not meaningful — retrain on your own data for that case.
    """)

    from src.predict_batch import validate_schema, predict_batch

    uploaded = st.file_uploader("Upload transaction CSV", type=["csv"])
    if uploaded is None:
        st.info("Waiting for a CSV upload...")
        st.stop()

    try:
        df_in = pd.read_csv(uploaded)
    except Exception as e:
        st.error(f"Could not parse CSV: {e}")
        st.stop()

    st.write(f"Loaded **{len(df_in):,}** rows, **{df_in.shape[1]}** columns")
    st.dataframe(df_in.head(3), use_container_width=True)

    missing = validate_schema(df_in)
    if missing:
        st.error(f"Missing required columns: {missing}")
        st.stop()

    if st.button("Score all rows", type="primary"):
        with st.spinner("Scoring — this may take a minute for large files..."):
            result = predict_batch(df_in)
        n = len(result)
        flagged = int(result["fraud_decision"].sum())
        st.success(
            f"Scored **{n:,}** rows — **{flagged:,}** flagged as fraud "
            f"({flagged / n * 100:.2f}%)"
        )

        st.subheader("Scored rows (first 50)")
        display_cols = ["fraud_probability", "fraud_decision"]
        st.dataframe(result[display_cols].head(50), use_container_width=True)

        st.subheader("Download")
        csv_out = result.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download full results as CSV",
            csv_out,
            "fraud_scored.csv",
            "text/csv",
        )