"""
Helper functions used across the capstone.

These are the metrics that fintech risk, fraud and analytics teams report every
day. You may use them as-is; read the code so you can explain each one in a
viva or interview.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


# ----------------------------------------------------------------------------
# Credit-risk metrics
# ----------------------------------------------------------------------------
def gini(y_true, y_score) -> float:
    """Gini coefficient = 2*AUC - 1. Credit teams quote Gini rather than AUC."""
    return 2 * roc_auc_score(y_true, y_score) - 1


def ks_statistic(y_true, y_score) -> float:
    """Kolmogorov-Smirnov: max distance between cumulative score distributions
    of bads and goods. Typical acceptable range for retail scorecards: 0.30-0.50."""
    df = pd.DataFrame({"y": np.asarray(y_true), "s": np.asarray(y_score)}).sort_values("s")
    cum_bad = (df["y"] == 1).cumsum() / max((df["y"] == 1).sum(), 1)
    cum_good = (df["y"] == 0).cumsum() / max((df["y"] == 0).sum(), 1)
    return float((cum_bad - cum_good).abs().max())


def pd_to_score(pd_hat, base_score: int = 600, base_odds: float = 19.0, pdo: int = 40,
                lo: int = 300, hi: int = 900) -> np.ndarray:
    """Convert a probability of default (PD) into a bureau-style score.

    base_score points correspond to good:bad odds of `base_odds`, and every `pdo`
    points the odds double (Points to Double the Odds). Higher score = safer.
    """
    p = np.clip(np.asarray(pd_hat, dtype=float), 1e-6, 1 - 1e-6)
    odds = (1 - p) / p
    factor = pdo / np.log(2)
    offset = base_score - factor * np.log(base_odds)
    return np.clip(np.round(offset + factor * np.log(odds)), lo, hi).astype(int)


def population_stability_index(expected, actual, bins: int = 10) -> float:
    """PSI between development (expected) and recent (actual) distributions.
    Rule of thumb: <0.10 stable, 0.10-0.25 monitor, >0.25 significant shift."""
    expected = pd.Series(expected).dropna()
    actual = pd.Series(actual).dropna()
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    e = pd.cut(expected, edges).value_counts(normalize=True, sort=False).values
    a = pd.cut(actual, edges).value_counts(normalize=True, sort=False).values
    e, a = np.clip(e, 1e-4, None), np.clip(a, 1e-4, None)
    return float(np.sum((a - e) * np.log(a / e)))


def decile_table(y_true, pd_hat, n: int = 10) -> pd.DataFrame:
    """Rank-ordering table: bad rate by risk decile (decile 1 = riskiest)."""
    df = pd.DataFrame({"y": np.asarray(y_true), "pd": np.asarray(pd_hat)})
    df["decile"] = pd.qcut(df["pd"].rank(method="first", ascending=False), n, labels=range(1, n + 1))
    out = df.groupby("decile", observed=True).agg(count=("y", "size"), bads=("y", "sum"),
                                                  avg_pd=("pd", "mean"))
    out["bad_rate"] = out["bads"] / out["count"]
    out["cum_bad_capture"] = out["bads"].cumsum() / out["bads"].sum()
    return out


# ----------------------------------------------------------------------------
# Fraud / AML metrics
# ----------------------------------------------------------------------------
def precision_at_k(y_true, y_score, k: int) -> float:
    """Share of true frauds among the k highest-scored transactions.
    Mirrors an operations team that can only review k alerts per period."""
    order = np.argsort(-np.asarray(y_score))[:k]
    return float(np.asarray(y_true)[order].mean())


def recall_at_k(y_true, y_score, k: int) -> float:
    y_true = np.asarray(y_true)
    order = np.argsort(-np.asarray(y_score))[:k]
    return float(y_true[order].sum() / max(y_true.sum(), 1))


def expected_cost(y_true, y_pred, cost_fn: float, cost_fp: float) -> float:
    """Total business cost of a fraud decision rule.
    cost_fn: average loss when fraud is missed; cost_fp: cost of a false alert
    (analyst time + customer friction)."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    fn = ((y_true == 1) & (y_pred == 0)).sum()
    fp = ((y_true == 0) & (y_pred == 1)).sum()
    return float(fn * cost_fn + fp * cost_fp)
