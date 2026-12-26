"""
Batch scoring for PaySim-schema transaction data.

Reusable by the dashboard (file upload) and any future API.

Requires the PaySim 11-column schema:
  step, type, amount, nameOrig, oldbalanceOrg, newbalanceOrig,
  nameDest, oldbalanceDest, newbalanceDest, isFraud, isFlaggedFraud

Optional: nameOrig / nameDest — if absent, velocity features default to 0.
"""
from pathlib import Path
import joblib
import pandas as pd

THRESHOLD = 0.13

_REQUIRED_COLS = [
    "step", "type", "amount",
    "oldbalanceOrg", "newbalanceOrig",
    "oldbalanceDest", "newbalanceDest",
    "isFraud", "isFlaggedFraud",
]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply the Phase 5 feature engineering to `df`.

    Requires: step, type, amount, oldbalanceOrg, oldbalanceDest.
    Optional: nameOrig, nameDest (velocity features default to 0 if absent).
    """
    df = df.copy()

    # Group A — balance-derived (from before-values only)
    df["org_balance_after_expected"] = df["oldbalanceOrg"] - df["amount"]
    df["drain_ratio"] = df["amount"] / (df["oldbalanceOrg"] + 1)
    df["amount_over_dest_bal"] = df["amount"] / (df["oldbalanceDest"] + 1)

    # Group B — time-derived
    df["hour_of_day"] = df["step"] % 24
    df["day"] = df["step"] // 24

    # Group C — velocity (causal: sorted by step, count prior + current)
    if "nameOrig" in df.columns:
        df = df.sort_values("step")
        df["orig_tx_count_prior"] = df.groupby("nameOrig").cumcount()
    else:
        df["orig_tx_count_prior"] = 0
    if "nameDest" in df.columns:
        df["dest_tx_count_prior"] = df.groupby("nameDest").cumcount()
    else:
        df["dest_tx_count_prior"] = 0

    # Type one-hot (must match training column names)
    df["type_TRANSFER"] = (df["type"] == "TRANSFER").astype(int)
    df["type_CASH_OUT"] = (df["type"] == "CASH_OUT").astype(int)

    return df


def validate_schema(df: pd.DataFrame) -> list[str]:
    """Return list of missing required columns. Empty list = OK."""
    return [c for c in _REQUIRED_COLS if c not in df.columns]


def predict_batch(df: pd.DataFrame, model_path: Path | str | None = None) -> pd.DataFrame:
    """
    Score each row of `df`. Returns df with columns added:
      - fraud_probability (float, 0–1)
      - fraud_decision    (int, 0/1 at threshold 0.13)

    Rows must satisfy the PaySim schema. The caller should call
    validate_schema() first — this function assumes valid input.
    """
    model_path = (
        Path(model_path)
        if model_path is not None
        else Path(__file__).resolve().parent.parent / "models" / "fraud_model.joblib"
    )
    artifact = joblib.load(model_path)
    pipe = artifact["pipeline"]
    feature_cols = artifact["feature_columns"]

    engineered = engineer_features(df)
    # Reorder to match training column order
    X = engineered[feature_cols]
    proba = pipe.predict_proba(X)[:, 1]
    decision = (proba >= THRESHOLD).astype(int)

    out = df.copy()
    out["fraud_probability"] = proba
    out["fraud_decision"] = decision
    return out