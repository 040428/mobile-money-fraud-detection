"""
Train the final model (LR + SMOTE) and save the artifact for the dashboard.

Run from project root, with .venv active:
    python -m src.train_and_save
"""
from pathlib import Path
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from imblearn.over_sampling import SMOTE

def main():
    root = Path(__file__).resolve().parent.parent
    csv = root / "data" / "raw" / "PS_20174392719_1491204439457_log.csv"
    model_path = root / "models" / "fraud_model.joblib"
    meta_path  = root / "models" / "model_metadata.json"
    model_path.parent.mkdir(exist_ok=True)

    print(f"Loading {csv}")
    df = pd.read_csv(csv)
    # Scope to fraud-bearing types (Phase 4 decision)
    model_df = df[df["type"].isin(["TRANSFER", "CASH_OUT"])].sort_values("step").copy()

    # Feature engineering (Phase 5)
    model_df["org_balance_after_expected"] = model_df["oldbalanceOrg"] - model_df["amount"]
    model_df["drain_ratio"] = model_df["amount"] / (model_df["oldbalanceOrg"] + 1)
    model_df["amount_over_dest_bal"] = model_df["amount"] / (model_df["oldbalanceDest"] + 1)
    model_df["hour_of_day"] = model_df["step"] % 24
    model_df["day"] = model_df["step"] // 24
    model_df["orig_tx_count_prior"] = model_df.groupby("nameOrig").cumcount()
    model_df["dest_tx_count_prior"] = model_df.groupby("nameDest").cumcount()

    X = pd.get_dummies(model_df[["step", "amount", "oldbalanceOrg", "oldbalanceDest", "type",
                                 "org_balance_after_expected", "drain_ratio",
                                 "amount_over_dest_bal", "hour_of_day", "day",
                                 "orig_tx_count_prior", "dest_tx_count_prior"]],
                       columns=["type"], drop_first=False)
    y = model_df["isFraud"].values

    # Reproduce Phase 6 split & SMOTE (same seed)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    smote = SMOTE(random_state=42, sampling_strategy=0.1)
    X_smote, y_smote = smote.fit_resample(X_train, y_train)

    pipe = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000, class_weight=None)
    )
    pipe.fit(X_smote, y_smote)
    print("Model trained")

    # Save
    joblib.dump({"pipeline": pipe, "feature_columns": list(X.columns)}, model_path)
    print(f"Saved model to {model_path}")
    print(f"  feature columns: {len(X.columns)}")

if __name__ == "__main__":
    main()