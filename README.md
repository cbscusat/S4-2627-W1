# KayalPay FinTech Analytics Capstone
### Credit scoring · UPI fraud & AML monitoring · Complaint-routing NLP

**Programme:** M.Sc. Econometrics and Financial Technology. Centre for Budget Studies, CUSAT  
**Course link:** FinTech (Modules 1–5) + Machine Learning / Deep Learning  
**Format:** Teams of 3–4 · 4 weeks · Python (pandas, scikit-learn, Keras **or** PyTorch)

> KayalPay is a **fictional** company and every dataset in this repository is **synthetic**.
> The data was generated to behave like real Indian digital-lending and UPI data, including messy
> records, missing values and a few deliberate traps.

---

## 1. The business situation

**KayalPay Finserv Pvt. Ltd.** is a Kochi-based fintech. It runs a UPI payments app with 2.5 lakh
monthly users and, through an NBFC partner, offers small digital personal loans
(₹5,000–₹5,00,000) to app users.

The Chief Risk Officer (CRO) has given your analytics team three problems:

| # | Problem | Why it matters |
|---|---------|----------------|
| A | Loan losses are higher than planned. The current rule ("approve if bureau score ≥ 650") rejects every **new-to-credit (NTC)** customer and still lets risky borrowers through. | Profitability and financial inclusion |
| B | Customers are losing money to **account-takeover and scam payments**. The fraud desk has **two analysts who can review about 10 alerts a day**. The compliance team also suspects someone is **structuring** transfers to stay below an internal ₹50,000 reporting threshold. | Customer trust, regulatory exposure (AML) |
| C | The support team receives thousands of complaints a month in English, Hinglish and Manglish. Urgent cases (fraud, abusive recovery calls) wait in the same queue as cashback queries. | Customer protection, grievance redressal timelines |

You are the analytics team. You will hand over **working models, scored files and a short
memo the CRO can act on**, which is what a fintech data team actually delivers.

---

## 2. Work packages

### Part A: Alternative-data credit scoring (40%)
*Syllabus: Module 4 (Alternative Lending, Digital Credit, P2P), Module 2 (ML), Module 3 (Risk)*

Data: `data/loan_applications_train.csv` (Jan 2024–Jun 2025, with outcome) and
`data/loan_applications_test.csv` (Jul–Dec 2025, **no outcome**).

1. **Data audit.** Find and fix the data-quality problems: duplicates, impossible values,
   unit errors, inconsistent categories. Write down every rule you apply.
2. **Leakage check.** One column could not be known at application time. Find it,
   prove it with a number, and drop it. Explain why `interest_rate` is also a problem.
3. **Feature engineering.** Build at least these credit features: FOIR (fixed obligations to
   income, including the proposed EMI), loan-to-income, an NTC flag, and UPI-inflow-to-income.
4. **Out-of-time validation.** Develop on Jan–Dec 2024 and validate on Jan–Jun 2025. Do **not**
   use a random split. Explain why in one paragraph.
5. **Three models:**
   - Logistic regression (the regulator-friendly baseline; interpret the coefficients)
   - Gradient boosting (scikit-learn `HistGradientBoosting`, XGBoost or LightGBM)
   - A **deep neural network** in Keras or PyTorch, with embeddings or one-hot inputs, dropout and early stopping
6. **Report** AUC, **Gini**, **KS**, a **decile (rank-ordering) table** and a **calibration plot** for
   each model. Use `src/fintech_utils.py`.
7. **Credit policy.** Convert PD to a **300–900 score** (`pd_to_score`). Using LGD = 65% and an
   approximate net margin of 8% p.a. (after cost of funds and operating costs), choose a PD cut-off that maximises expected profit.
   Report approval rate, expected bad rate and profit, and how many **NTC** customers the new policy
   approves that the old ≥650 rule rejected.
8. **Fair lending check.** `gender` must **not** be a model input. Report approval rates by
   gender at your cut-off and comment.
9. **Explainability.** For any rejected applicant, produce the **top 3 reason codes**
   (SHAP, permutation importance or logistic contributions). Lenders have to explain rejections.
10. **Monitoring.** Compute the **PSI** of key variables and of the score between development
    data and the test period. Does the portfolio mix shift?
11. **Productionise.** Implement `score_applicant()` in `src/credit_api.py` so that
    `pytest tests/` passes.

### Part B: UPI fraud detection and AML monitoring (35%)
*Syllabus: Module 3 (Financial crime, AML, Cyber risk), Module 4 (Payments), Module 2 (AI/ML)*

Data: `data/upi_transactions.csv.gz`, about 2.8 lakh raw transactions from Sep–Nov 2025.
`is_fraud` is blank for transactions on or after **15 Nov 2025**. That is your test period.

1. **Feature engineering from raw logs.** This is most of the work. Examples: new device for this user,
   new payee, transaction velocity in the last 1 hour, amount relative to the user's *previous*
   median, night-time flag, city mismatch, time since previous transaction.
   ⚠️ Every feature must use **only past information**: no look-ahead.
2. **Time-based split.** Train before 1 Nov, validate 1–14 Nov.
3. **Handle extreme imbalance** (fraud is under 0.3%). Compare class weights, under-sampling and
   threshold tuning. Explain why accuracy is useless here.
4. **Models:** a supervised model (gradient boosting) and an **unsupervised deep model**: an
   **autoencoder** trained only on genuine transactions, using reconstruction error as the anomaly score.
   Compare both with Isolation Forest. Which works best, and why?
5. **Operations metric.** The desk reviews **10 alerts/day**. Report **precision@k and recall@k**
   for k = 10 × number of days, and the **expected cost** with a missed fraud costing ₹15,000 and
   a false alert costing ₹150.
6. **AML structuring rule.** Write a transparent rule that flags users who make repeated
   transfers just below ₹50,000 within a short window. List the flagged `user_id`s and explain why a
   **rule** (not ML) is appropriate here (Module 3: RegTech, explainability, audit trail).

### Part C: Complaint classification and routing (25%)
*Syllabus: Module 2 (NLP, Chatbots), Module 3 (Conduct risk)*

Data: `data/complaints_train.csv` (labelled) and `data/complaints_test.csv`.

1. Clean the text (lower-casing, numbers, typos; keep Hinglish/Manglish tokens and think about why).
2. Baseline: **TF-IDF + logistic regression**. Report macro-F1 and a confusion matrix.
3. Deep model: an **embedding + LSTM/GRU or 1-D CNN** in Keras/PyTorch. *(Bonus: fine-tune a small
   multilingual transformer such as `distilbert-base-multilingual-cased` or `MuRIL`.)*
4. **Priority routing.** Map categories to P1/P2/P3 (P1 = `unauthorized_transaction`,
   `loan_recovery_harassment`; P2 = `upi_payment_failed`, `account_access`; P3 = rest).
   Recall on P1 matters more than overall accuracy. Tune for it and justify the trade-off.
5. **Error analysis.** Show 10 misclassified complaints and explain what went wrong.
6. *(Bonus)* A small FAQ **chatbot**: TF-IDF retrieval of the closest answer from a FAQ table you write.

---

## 3. Deliverables (what you push to your team's GitHub repo)

| Deliverable | Location |
|---|---|
| Three clean, *re-runnable* notebooks (Restart & Run All must work) | `notebooks/` |
| Prediction files in the exact format of `submissions/README.md` | `submissions/` |
| `score_applicant()` passing all tests | `src/credit_api.py` |
| A **model card** for the credit model | `reports/model_card.md` (template in `templates/`) |
| A **2-page memo to the CRO**: recommendation, numbers and risks, no code | `reports/cro_memo.md` (template in `templates/`) |
| 10-minute presentation + viva | Final week |

Your instructor will score your `submissions/` against hidden test labels.

---

## 4. Assessment rubric (100 marks)

| Area | Marks | What earns full marks |
|---|---|---|
| Data audit and leakage | 10 | All issues found and documented; leakage proven and removed |
| Feature engineering | 15 | Meaningful credit and fraud features; **no look-ahead** in fraud features |
| Modelling, incl. deep learning | 20 | Correct validation design; DL model built properly (early stopping, no test peeking) |
| Hidden-test performance | 15 | Credit Gini, fraud precision@k, NLP macro-F1 relative to class |
| Business translation | 15 | Profit-based cut-off, alert-capacity thinking, P1 routing, NTC inclusion |
| Responsible AI and regulation | 10 | Fairness check, reason codes, PSI monitoring, AML rule rationale |
| Engineering quality | 10 | Tests pass, reproducible notebooks, clean Git history, README |
| Memo and viva | 5 | A non-technical CRO could act on it |

Indicative benchmarks on the hidden test set for a strong submission: credit Gini ≈ 0.45–0.50;
fraud recall@150 ≈ 0.5; complaint macro-F1 ≈ 0.90+. Beating these by leaking test information
scores **zero** for that part.

---

## 5. Getting started

```bash
git clone <this-repo-url>
cd fintech-capstone-digital-lending
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab
```
Google Colab also works. Upload the repo or `git clone` inside Colab.

```
├── data/                  # datasets + data dictionary (data/README.md)
├── notebooks/             # starter notebooks 01, 02, 03 with TODOs
├── src/
│   ├── fintech_utils.py   # Gini, KS, PSI, decile table, precision@k, score scaling
│   └── credit_api.py      # TODO: implement score_applicant()
├── tests/                 # pytest tests for the scoring function
├── templates/             # model card + CRO memo templates
├── submissions/           # put your prediction files here (format in README)
└── reports/               # your model card and memo
```

## 6. Ground rules (as in industry)
- **Git workflow:** each member works on a branch and merges via pull request. Commit history is assessed.
- **Continuous integration:** GitHub Actions (`.github/workflows/tests.yml`) runs `pytest` on every push. It fails until you implement `score_applicant()`; get it to green. Commit your trained `models/credit_model.joblib` (keep it under 50 MB) so CI can load it.
- No test-set labels exist in this repo. Do not try to reverse-engineer them.
- `gender` is a protected attribute: use it **only** for the fairness audit.
- Cite any code you adapt from the internet or from AI assistants in the notebook.

## 7. Skills you can put on your CV after this project
Credit scorecard development (PD, Gini/KS, OOT validation, PSI) · Profit-based credit policy ·
Fraud feature engineering on transaction logs · Imbalanced classification · Autoencoder anomaly detection ·
AML rule design · Multilingual text classification · Model cards and explainability · Git and testing.
