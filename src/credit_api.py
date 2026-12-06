"""
Production scoring interface for the KayalPay credit model.

In a real fintech this function sits behind an API that the loan app calls in
real time. It must:
  * accept one applicant as a dict of raw application fields (as in the CSV),
  * work when optional fields are missing (e.g. bureau_score for NTC customers),
  * return a decision the app can show to the customer, with reason codes.

TODO (Part A, step 11):
  1. Save your trained pipeline with joblib, e.g. `joblib.dump(model, "models/credit_model.joblib")`.
  2. Load it once at module import.
  3. Implement score_applicant() below so that `pytest tests/` passes.
"""
from __future__ import annotations

from typing import Any, Dict

PD_CUTOFF = 0.15  # TODO: replace with your profit-maximising cut-off


def score_applicant(applicant: Dict[str, Any]) -> Dict[str, Any]:
    """Score one loan applicant.

    Parameters
    ----------
    applicant : dict
        Raw fields, e.g. {"age": 29, "monthly_income": 32000, "bureau_score": None, ...}

    Returns
    -------
    dict with keys:
        "pd"           : float in [0, 1]   probability of 90+ DPD default
        "score"        : int in [300, 900] (use fintech_utils.pd_to_score)
        "decision"     : "APPROVE" or "DECLINE"
        "reason_codes" : list of exactly 3 short strings explaining the main risk drivers,
                         e.g. ["High FOIR", "Many lending apps installed", "Irregular income"]
    """
    raise NotImplementedError("Implement score_applicant() for Part A step 11")
