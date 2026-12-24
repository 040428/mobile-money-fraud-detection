"""
Load the PaySim CSV into a SQLite database.

Usage (from project root, with .venv active):
    python -m src.load_to_sqlite
"""
import sqlite3
from pathlib import Path
import pandas as pd

def main():
    # Paths
    project_root = Path(__file__).resolve().parent.parent
    csv_path   = project_root / "data" / "raw" / "PS_20174392719_1491204439457_log.csv"
    db_path    = project_root / "sql" / "transactions.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Reading CSV: {csv_path}")
    # Only the columns we need for SQL analysis (skip identifiers with huge cardinality
    # for now — except nameOrig, useful for account-level queries).
    cols = ["step", "type", "amount", "oldbalanceOrg", "newbalanceOrig",
            "oldbalanceDest", "newbalanceDest", "isFraud", "isFlaggedFraud"]
    df = pd.read_csv(csv_path, usecols=cols)
    print(f"Loaded {len(df):,} rows")

    # Create SQLite DB
    if db_path.exists():
        db_path.unlink()
        print(f"Removed existing {db_path}")

    conn = sqlite3.connect(str(db_path))
    # Load: table `transactions`. Use chunks for memory safety.
    df.to_sql("transactions", conn, if_exists="replace", index=False, chunksize=100_000)
    conn.close()
    print(f"Wrote {db_path} ({db_path.stat().st_size / 1e6:.1f} MB)")

if __name__ == "__main__":
    main()