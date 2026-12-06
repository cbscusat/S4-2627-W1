# Submission format

Put exactly these four CSV files in this folder. The instructor scores them against hidden labels.
Column names must match exactly. Every ID in the test file must appear once.

| File | Columns | Notes |
|---|---|---|
| `credit_predictions.csv` | `application_id, pd, score` | One row per row of `loan_applications_test.csv`. `pd` is the probability of default in 0–1. `score` is an integer from 300 to 900 |
| `fraud_predictions.csv` | `txn_id, fraud_score` | One row per transaction with blank `is_fraud` (15 Nov 2025 onwards). Higher = more suspicious |
| `aml_flags.csv` | `user_id` | Users your structuring rule flags (whole 3-month period) |
| `complaint_predictions.csv` | `complaint_id, category, priority` | One row per row of `complaints_test.csv` |

What is measured:
- **Credit:** Gini, Brier score, calibration (mean PD vs. actual default rate), approval-rate ratio F/M
- **Fraud:** PR-AUC, precision@150, recall@150 (≈ 10 alerts/day for 15 days)
- **AML:** precision and recall of flagged users
- **Complaints:** macro-F1 on category, recall of P1 complaints

Example (first lines of `credit_predictions.csv`):
```
application_id,pd,score
APP119587,0.0821,611
APP119588,0.2410,544
```
