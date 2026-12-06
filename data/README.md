# Data dictionary

All data is **synthetic** and was generated for teaching. Amounts are in Indian Rupees (₹).

## 1. `loan_applications_train.csv` / `loan_applications_test.csv`
One row per loan application that KayalPay **approved and disbursed** under its old policy.
Train covers Jan 2024–Jun 2025; test covers Jul–Dec 2025 (no outcome column).

| Column | Description |
|---|---|
| application_id | Unique application ID |
| application_date | Date the application was submitted |
| age | Applicant age in years |
| gender | M / F. **Protected attribute: for the fairness audit only, never as a model input** |
| state | State of residence |
| city_tier | 1 = metro, 2 = tier-2 city, 3 = tier-3 / semi-urban |
| employment_type | salaried / self_employed / gig_worker / small_business |
| monthly_income | Declared monthly income (₹) |
| months_current_job | Months with current employer / in current business |
| bureau_score | Credit bureau score (300–900). **Blank = new-to-credit (no bureau history)** |
| num_active_loans | Active loans on the bureau report |
| existing_emi | Total monthly EMI on existing loans (₹) |
| salary_credit_regular | 1 if a regular monthly salary credit is seen in the linked bank account (Account Aggregator data) |
| upi_txn_count_3m | Number of UPI transactions in the last 3 months |
| avg_monthly_upi_inflow | Average monthly UPI inflow (₹) |
| upi_inflow_cv | Coefficient of variation of monthly UPI inflows (income volatility) |
| bill_payment_ontime_ratio | Share of utility / mobile bills paid on time in the last 12 months |
| device_os | android / ios |
| device_age_months | Months since the phone was first seen by the app |
| num_lending_apps_installed | Other lending apps detected on the device (with consent) |
| loan_purpose | Stated purpose |
| loan_amount | Sanctioned amount (₹) |
| tenure_months | Loan tenure |
| interest_rate | Annual interest rate assigned by the **old** pricing rule |
| collection_calls_count | Number of collection calls made to the borrower *(train only)* |
| **default_90dpd** | **Target**: 1 if the loan became 90+ days past due within 12 months *(train only)* |

> Note: because only approved loans have outcomes, this is a *through-the-door vs. booked* population
> problem (**reject inference**). You do not need to solve it, but mention it in your model card.

## 2. `upi_transactions.csv.gz`
Raw outgoing UPI transactions for a sample of 2,500 users, 1 Sep–29 Nov 2025.
Read it directly with `pd.read_csv("data/upi_transactions.csv.gz", parse_dates=["timestamp"])`.

| Column | Description |
|---|---|
| txn_id | Unique transaction ID |
| timestamp | Date-time of the transaction |
| user_id | Paying customer |
| payee_id | Receiving VPA / merchant (anonymised) |
| merchant_category | grocery, fuel, food_delivery, ecommerce, utilities, travel, electronics, jewellery, gaming, p2p_transfer |
| amount | Transaction amount (₹) |
| device_id | Device fingerprint used for the transaction |
| txn_city | City of the transaction (from IP / GPS) |
| user_home_city | Customer's registered city |
| account_age_days | Days since the customer opened the account |
| **is_fraud** | **Target**: 1 = confirmed fraud (customer dispute upheld). **Blank from 15 Nov 2025 onwards = test period** |

## 3. `complaints_train.csv` / `complaints_test.csv`
Customer complaints from app chat, email, Twitter and call-centre transcripts (Apr–Nov 2025).

| Column | Description |
|---|---|
| complaint_id | Unique ID |
| date | Date received |
| channel | app_chat / email / twitter / call_centre_transcript |
| complaint_text | Free text (English, Hinglish, Manglish; contains typos) |
| **category** | **Target** (8 classes, train only): upi_payment_failed, loan_recovery_harassment, kyc_issue, unauthorized_transaction, emi_interest_query, refund_cashback, account_access, credit_report_dispute |
| priority | P1 / P2 / P3, derived from category *(train only)* |

About 4% of training labels are believed to be wrong (annotators disagreed), as in real support data.
