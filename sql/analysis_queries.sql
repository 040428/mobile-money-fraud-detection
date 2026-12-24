-- ============================================================
-- PaySim Fraud Analysis — SQL Queries
-- Run against: sql/transactions.db (table: transactions)
-- ============================================================

-- Q1. Fraud rate by transaction type.
-- Why: identifies where fraud is concentrated. Guides which types
-- to prioritize for monitoring.
SELECT
    type,
    COUNT(*)                             AS total_transactions,
    SUM(isFraud)                         AS fraud_transactions,
    ROUND(100.0 * SUM(isFraud) / COUNT(*), 4) AS fraud_rate_pct
FROM transactions
GROUP BY type
ORDER BY fraud_rate_pct DESC;

-- Q2. Total fraud amount by type — absolute exposure.
-- Why: a type can have a low fraud rate but a huge absolute loss.
SELECT
    type,
    COUNT(*)                             AS total_transactions,
    SUM(CASE WHEN isFraud = 1 THEN amount ELSE 0 END) AS total_fraud_amount,
    ROUND(SUM(CASE WHEN isFraud = 1 THEN amount ELSE 0 END)
          / NULLIF(COUNT(CASE WHEN isFraud = 1 THEN 1 END), 0), 2) AS avg_fraud_amount
FROM transactions
GROUP BY type
ORDER BY total_fraud_amount DESC;

-- Q3. Fraud rate by hour of day (derived from step).
-- Why: time-of-day patterns — do fraudsters operate at specific hours?
-- Helps design real-time monitoring windows.
SELECT
    (step % 24)                          AS hour_of_day,
    COUNT(*)                             AS total_transactions,
    SUM(isFraud)                         AS fraud_transactions,
    ROUND(100.0 * SUM(isFraud) / COUNT(*), 4) AS fraud_rate_pct
FROM transactions
GROUP BY step % 24
ORDER BY hour_of_day;

-- Q4. Fraud amount distribution — bucketed.
-- Why: are frauds concentrated in a particular amount band?
-- Helps define transaction-amount screening thresholds.
SELECT
    CASE
        WHEN amount < 1000              THEN '< 1k'
        WHEN amount < 10000             THEN '1k - 10k'
        WHEN amount < 100000            THEN '10k - 100k'
        WHEN amount < 1000000           THEN '100k - 1M'
        ELSE '>= 1M'
    END                                  AS amount_band,
    COUNT(*)                             AS transactions,
    SUM(isFraud)                         AS fraud_count,
    ROUND(100.0 * SUM(isFraud) / COUNT(*), 4) AS fraud_rate_pct
FROM transactions
GROUP BY amount_band
ORDER BY MIN(amount);

-- Q5. Top 10 days with highest fraud counts.
-- Why: temporal spikes — the data-engineering team should look
-- for coordinated fraud events on specific days.
SELECT
    (step / 24)                          AS day_number,
    COUNT(*)                             AS total_transactions,
    SUM(isFraud)                         AS fraud_count,
    ROUND(100.0 * SUM(isFraud) / COUNT(*), 4) AS fraud_rate_pct
FROM transactions
WHERE isFraud = 1
GROUP BY step / 24
ORDER BY fraud_count DESC
LIMIT 10;

-- Q6. How many frauds did the existing system (isFlaggedFraud) miss?
-- Why: benchmark for "existing system vs. what we can detect" —
-- motivates the ML system.
SELECT
    isFlaggedFraud,
    COUNT(*)                             AS transactions,
    SUM(isFraud)                         AS actual_fraud
FROM transactions
GROUP BY isFlaggedFraud;

-- Q7. The "drain the account" signature — fraud vs. legit.
-- Why: quantifies the PaySim artifact discovered in Phase 7 — amount
-- ≈ oldbalanceOrg for fraud. Confirms via SQL what we found in Python.
SELECT
    isFraud,
    COUNT(*)                             AS transactions,
    ROUND(AVG(amount / NULLIF(oldbalanceOrg, 0)), 2) AS avg_amount_over_balance,
    ROUND(AVG(oldbalanceOrg - amount), 2)            AS avg_balance_remaining
FROM transactions
WHERE type IN ('TRANSFER', 'CASH_OUT')
GROUP BY isFraud;

-- Q8. HAVING — accounts with the highest fraud involvement (if nameOrig loaded).
-- Placeholder — only run if nameOrig was included in the load.
-- SELECT nameOrig, COUNT(*) AS txn_count, SUM(isFraud) AS fraud_count
-- FROM transactions
-- GROUP BY nameOrig
-- HAVING fraud_count >= 3
-- ORDER BY fraud_count DESC
-- LIMIT 20;