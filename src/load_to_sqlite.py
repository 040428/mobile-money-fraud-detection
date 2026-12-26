"""
Load the PaySim CSV into a SQLite database.

Usage (from project root, with .venv active):
    python -m src.load_to_sqlite
    python -m src.load_to_sqlite --if-missing    # skip if DB already exists
"""
import argparse
import sqlite3
import sys
from pathlib import Path
import pandas as pd


def find_csv(raw_dir: Path) -> Path:
    """Locate the PaySim CSV in data/raw/ (any *.csv)."""
    csvs = list(raw_dir.glob("*.csv"))
    if not csvs:
        raise FileNotFoundError(
            f"No CSV found in {raw_dir}. Download PaySim first:\n"
            f"  python -m kaggle datasets download -d ealaxi/paysim1 -p data/raw --unzip"
        )
    if len(csvs) > 1:
        print(f"Multiple CSVs found in {raw_dir}: {[c.name for c in csvs]}")
        print(f"Using: {csvs[0].name}")
    return csvs[0]


def main():
    parser = argparse.ArgumentParser(description="Load PaySim CSV into SQLite")
    parser.add_argument(
        "--if-missing",
        action="store_true",
        help="Skip loading if the DB already exists (idempotent rerun).",
    )
    args = parser.parse_args()

    # Paths
    project_root = Path(__file__).resolve().parent.parent
    raw_dir = project_root / "data" / "raw"
    db_path = project_root / "sql" / "transactions.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)

    if args.if_missing and db_path.exists():
        print(f"DB already exists at {db_path} ({db_path.stat().st_size / 1e6:.1f} MB) — skipping.")
        return

    csv_path = find_csv(raw_dir)
    print(f"Reading CSV: {csv_path}")

    cols = [
        "step", "type", "amount",
        "oldbalanceOrg", "newbalanceOrig",
        "oldbalanceDest", "newbalanceDest",
        "isFraud", "isFlaggedFraud",
    ]
    df = pd.read_csv(csv_path, usecols=cols)
    print(f"Loaded {len(df):,} rows")

    # Atomic write: write to temp DB, then rename. If load fails halfway,
    # the previous DB survives.
    tmp_db = db_path.with_suffix(".db.tmp")
    if tmp_db.exists():
        tmp_db.unlink()

    print(f"Writing to {tmp_db.name} (this takes 2-3 minutes)...")
    conn = sqlite3.connect(str(tmp_db))
    df.to_sql("transactions", conn, if_exists="replace", index=False, chunksize=100_000)
    conn.close()

    # Atomic rename
    if db_path.exists():
        db_path.unlink()
    tmp_db.rename(db_path)

    print(f"Wrote {db_path} ({db_path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    try:
        main()
    except FileNotFoundError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)