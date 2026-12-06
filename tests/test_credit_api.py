"""Run with:  pytest tests/ -v   (from the repository root)"""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from credit_api import score_applicant  # noqa: E402

GOOD = {
    "application_date": "2025-08-10", "age": 34, "gender": "F", "state": "Kerala", "city_tier": 2,
    "employment_type": "salaried", "monthly_income": 65000, "months_current_job": 60,
    "bureau_score": 790, "num_active_loans": 1, "existing_emi": 3000, "salary_credit_regular": 1,
    "upi_txn_count_3m": 110, "avg_monthly_upi_inflow": 66000, "upi_inflow_cv": 0.08,
    "bill_payment_ontime_ratio": 0.98, "device_os": "android", "device_age_months": 30,
    "num_lending_apps_installed": 0, "loan_purpose": "consumer_durable", "loan_amount": 50000,
    "tenure_months": 12, "interest_rate": 15.0,
}
RISKY = {**GOOD, "employment_type": "gig_worker", "monthly_income": 14000, "bureau_score": 560,
         "num_active_loans": 4, "existing_emi": 6000, "salary_credit_regular": 0, "upi_inflow_cv": 1.2,
         "bill_payment_ontime_ratio": 0.55, "num_lending_apps_installed": 7, "loan_amount": 120000,
         "loan_purpose": "debt_consolidation", "months_current_job": 2}
NTC = {**GOOD, "bureau_score": None, "num_active_loans": 0, "existing_emi": 0}


@pytest.mark.parametrize("app", [GOOD, RISKY, NTC])
def test_output_schema(app):
    out = score_applicant(app)
    assert set(out) >= {"pd", "score", "decision", "reason_codes"}
    assert 0.0 <= out["pd"] <= 1.0
    assert isinstance(out["score"], int) and 300 <= out["score"] <= 900
    assert out["decision"] in {"APPROVE", "DECLINE"}
    assert isinstance(out["reason_codes"], list) and len(out["reason_codes"]) == 3


def test_rank_ordering():
    assert score_applicant(GOOD)["pd"] < score_applicant(RISKY)["pd"]
    assert score_applicant(GOOD)["score"] > score_applicant(RISKY)["score"]


def test_new_to_credit_is_scored_not_crashed():
    out = score_applicant(NTC)
    assert out["pd"] == out["pd"]  # not NaN


def test_gender_does_not_change_decision():
    a = score_applicant({**GOOD, "gender": "F"})
    b = score_applicant({**GOOD, "gender": "M"})
    assert abs(a["pd"] - b["pd"]) < 1e-9


def test_deterministic():
    assert score_applicant(RISKY) == score_applicant(RISKY)
