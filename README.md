# 🛡️ AI-Powered Mobile Money Fraud Detection

An **end-to-end Data Science project** that builds a fraud-detection system on the
[PaySim](https://www.kaggle.com/datasets/ealaxi/paysim1) synthetic mobile-money dataset:
exploration → leakage audit → feature engineering → supervised + unsupervised modeling →
SQL analytics → interactive Streamlit dashboard.

**Headline result:** the existing rule-based flag in PaySim catches **0.19%** of
fraud (16 of 8,213). A Logistic Regression + SMOTE classifier catches **~60%** at
~20% precision at the chosen operating point (threshold 0.13). An unsupervised
Isolation Forest provides a complementary anomaly-detection lens (ROC-AUC 0.90
without labels).

---

## 🖼️ Dashboard

![Overview](reports/screenshots/overview.png)

![Fraud Predict](reports/screenshots/predict.png)

The dashboard is a **4-page Streamlit app**:

| Page | What it shows |
|---|---|
| **Overview** | KPI cards (6.36M transactions, 8,213 fraud, 0.13% rate, $12.06B fraud amount), the isFlaggedFraud story |
| **Analytics** | Fraud-by-type, fraud-by-hour (peak at 3–5am), fraud-by-amount-band |
| **Model Performance** | Final metrics (ROC-AUC 0.944, PR-AUC 0.411, recall 0.60 at precision 0.20), the LR-vs-trees artifact explanation |
| **Fraud Predict** | Enter a transaction → risk probability + decision (FLAG / LEGIT) |

---

## 🎯 What this project demonstrates

- End-to-end data-science lifecycle on **6.36M transactions / 11 columns**
- Careful **leakage audit** — an explicit, committed contract for what's available at prediction time
- **Feature engineering** with ablation analysis (measure what actually helped)
- **Class-imbalance handling** — class weights, SMOTE, random undersampling, threshold tuning
- **Model comparison** (Logistic Regression vs. Random Forest vs. HistGradientBoosting)
  with a **documented synthetic-data artifact discovery**
- **SQL analytics** — 8 analytical queries over a 319 MB SQLite database
- **Unsupervised learning** — K-Means + Isolation Forest as a complementary lens
- **Time-series analysis** — daily fraud count stationarity, hourly pattern, edge-case days
- **Interactive Streamlit dashboard** — 4 pages, real-time prediction

---

## 🔑 Key findings

1. **Fraud lives only in TRANSFER and CASH_OUT** (0.77% and 0.18% fraud rates).
   CASH_IN, PAYMENT, DEBIT have zero fraud.
2. **The existing `isFlaggedFraud` rule catches 16 of 8,213 frauds (0.19%).**
   This is the project's business motivation.
3. **`newbalanceOrig` / `newbalanceDest` are outcome fields** — using them would
   leak future information. Excluded via the leakage contract.
4. **Tree models scored ROC-AUC 0.999 — too good to be true.** Investigation
   traced this to a PaySim artifact: fraud transactions set `amount ≈ oldbalanceOrg`
   (drain-the-account), which trees can split on with a single boundary. LR's
   **0.944** is the honest generalization estimate.
5. **SMOTE with threshold tuning is the best imbalance-handling strategy** —
   recall 0.60 at precision 0.20. Per-model threshold tuning is mandatory.
6. **Isolation Forest ROC-AUC 0.90 without labels** — fraud is structurally
   unusual, but at lower precision than supervised.
7. **Fraud rate peaks at hours 3–5 (~16–22%)** vs. the 0.13% daily average.
   Fraud count is *stationary* across the 30-day simulation — a PaySim artifact.
8. **Accuracy is useless here.** Baseline LR scores 99.76% accuracy while
   catching only 24% of fraud. All metric decisions in the project are made on
   precision / recall / F1 / ROC-AUC / PR-AUC.

---

## 🧠 The honest caveats

- **PaySim is synthetic.** Fraud-generation signatures (drain-the-account) do not
  exist in real fraud. Real-world model performance would differ.
- **This is an educational prototype**, not a production fraud-detection system
  (project doc Section 12). Real financial institutions need additional security,
  monitoring, and regulatory controls.
- **A risk score is not proof of fraud.** Human review should precede
  consequential action.
- **Tree model ROC-AUC 0.999 is an artifact** — reported as an upper bound
  under synthetic conditions, not a generalization estimate.

---

## 🏗️ Architecture


PaySim CSV (493 MB, 6.36M rows)
│
▼
┌──────────────────────────────────────────────────────────┐
│ Notebooks (analysis phases) │
│ 02_data_understanding — exploration, leakage, baseline │
│ 08_sql_analysis — 8 business queries │
│ 09_unsupervised_learning — K-Means, Isolation Forest │
│ 10_time_series_analysis — daily trends, hourly patterns │
└──────────────────────────────────────────────────────────┘
│
├──▶ src/load_to_sqlite.py → sql/transactions.db (319 MB)
├──▶ src/train_and_save.py → models/fraud_model.joblib
│
▼
┌──────────────────────────────────────────────────────────┐
│ dashboard/app.py (Streamlit) │
│ Overview | Analytics | Model Performance | Fraud Predict │
└──────────────────────────────────────────────────────────┘


**Design notes:**
- The dashboard reads **pre-aggregated SQL** and a **saved model** — it does not
  re-read the 493 MB CSV on every startup, and does not retrain on launch.
- The model artifact is the final LR+SMOTE pipeline (13 feature columns) saved
  via `joblib`.
- `requirements.txt` pins the runtime dependencies.

---

## 🚀 How to run

**Requirements:** Python 3.13, ~2 GB free disk (PaySim CSV + SQLite DB).

```powershell
# 1. Clone the repository
git clone https://github.com/<<< ADJUST: your-username >>>/mobile-money-fraud-detection.git
cd mobile-money-fraud-detection

# 2. Create and activate the venv
python -m venv .venv
.\.venv\Scripts\Activate.ps1        # Windows PowerShell
# source .venv/bin/activate          # macOS / Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Get the dataset — one of two options:
#
#   A) Kaggle CLI (requires ~/.kaggle/kaggle.json — see Kaggle account settings)
python -m kaggle datasets download -d ealaxi/paysim1 -p data/raw --unzip
#
#   B) Manual: download from https://www.kaggle.com/datasets/ealaxi/paysim1
#      and extract the CSV into data/raw/

# 5. Build the SQLite database  (once — ~2–3 min)
python -m src.load_to_sqlite

# 6. Train and save the final model  (once — ~2 min)
python -m src.train_and_save

# 7. Launch the dashboard
streamlit run dashboard/app.py

Open http://localhost:8501 in your browser.

Try the Fraud Predict page
Two example scenarios:

Scenario	type	amount	oldbalanceOrg	oldbalanceDest	step	Expected
"Drain" pattern	TRANSFER	450,000	450,000	0	200	⚠️ FLAG (~0.7+)
"Normal" pattern	TRANSFER	50,000	1,000,000	100,000	400	✓ LEGIT (~0.1)
📓 Notebooks (in analysis order)
Notebook	Phase	Purpose
notebooks/02_data_understanding.ipynb	2, 4–7	Exploration, leakage audit, baseline, feature engineering, imbalance handling, model comparison
notebooks/08_sql_analysis.ipynb	8	8 SQL queries (DB built by src/load_to_sqlite.py)
notebooks/09_unsupervised_learning.ipynb	9	K-Means + Isolation Forest
notebooks/10_time_series_analysis.ipynb	10	Daily fraud trend, spikes, hourly cycle

mobile-money-fraud-detection/
├── data/
│   ├── raw/                      # PaySim CSV (gitignored — download separately)
│   └── processed/
├── notebooks/
│   ├── 02_data_understanding.ipynb
│   ├── 08_sql_analysis.ipynb
│   ├── 09_unsupervised_learning.ipynb
│   └── 10_time_series_analysis.ipynb
├── src/
│   ├── __init__.py
│   ├── load_to_sqlite.py         # build sql/transactions.db from CSV
│   └── train_and_save.py         # train LR+SMOTE, save to models/fraud_model.joblib
├── dashboard/
│   └── app.py                    # Streamlit 4-page dashboard
├── sql/
│   ├── transactions.db           # gitignored
│   └── analysis_queries.sql      # 8 annotated SQL queries
├── models/
│   └── fraud_model.joblib        # gitignored — regenerated by train_and_save
├── reports/
│   ├── final_report.md
│   └── screenshots/
│       ├── overview.png
│       └── predict.png
├── requirements.txt
├── .gitignore
└── README.md

🧰 Tech stack
Category	Tools
Language	Python 3.13
Data	pandas, numpy
ML	scikit-learn, imbalanced-learn
Visualization	matplotlib, Streamlit
Database	SQLite (via Python sqlite3)
Persistence	joblib
Data access	Kaggle CLI
📄 Full report
See reports/final_report.md for the complete
methodology, per-phase results, artifact investigation details, and limitations.

📚 Dataset
PaySim — Synthetic Financial Datasets for Fraud Detection
Kaggle: ealaxi/paysim1 —
CC-BY-SA-4.0. Synthetic data; no real customer financial information.
The dataset is not committed to this repo (see .gitignore); follow Step 4
above to obtain it.

👤 Author
<<< ADJUST: Sincobile>>> — Data Science / AI / FinTech
 
 
---

## Before You Commit — Quick Checks

After pasting and saving, run:

```powershell
git status