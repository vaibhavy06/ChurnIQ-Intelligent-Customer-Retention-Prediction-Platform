"""Experimental uplift modelling module.

ARCHITECTURE ONLY + optional synthetic experiment.

The IBM Telco dataset contains NO treatment/control assignment and NO
intervention outcomes. Therefore:
  - No uplift claims can be made from this data.
  - ``SyntheticUpliftExperiment`` generates clearly-labelled synthetic
    data to demonstrate the modelling interface. Results are illustrative
    only and must never be presented as real business evidence.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
import pandas as pd


class UpliftModel(Protocol):
    """Interface for uplift estimators."""

    def fit(self, X: pd.DataFrame, treatment: np.ndarray,
            outcome: np.ndarray) -> UpliftModel: ...

    def predict_uplift(self, X: pd.DataFrame) -> np.ndarray: ...


@dataclass
class UpliftEstimate:
    customer_id: str
    uplift_score: float          # estimated P(outcome|T=1) - P(outcome|T=0)
    churn_probability: float
    recommended_action: str      # 'treat' | 'do_not_treat' | 'insufficient_evidence'
    confidence: str              # always 'low' until real experiment data exists
    caveats: list[str]


def two_model_uplift(X: pd.DataFrame, treatment: np.ndarray,
                     outcome: np.ndarray) -> np.ndarray:
    """Two-model (T-learner) uplift estimate.

    Trains separate outcome models on treated and control groups and
    returns the difference in predicted probabilities.
    """
    from sklearn.ensemble import HistGradientBoostingClassifier

    Xt = X[treatment == 1]
    yt = outcome[treatment == 1]
    Xc = X[treatment == 0]
    yc = outcome[treatment == 0]

    if len(Xt) < 30 or len(Xc) < 30:
        raise ValueError("Insufficient treated/control samples for uplift.")

    mt = HistGradientBoostingClassifier(random_state=42)
    mc = HistGradientBoostingClassifier(random_state=42)
    mt.fit(Xt, yt)
    mc.fit(Xc, yc)
    return mt.predict_proba(X)[:, 1] - mc.predict_proba(X)[:, 1]


class SyntheticUpliftExperiment:
    """Generate synthetic treatment/control data to exercise the interface.

    The synthetic DGP gives treated high-risk customers a higher retention
    probability. This is NOT real data — it exists only to demonstrate the
    pipeline and must be labelled as synthetic everywhere it is used.
    """

    def __init__(self, n: int = 2000, seed: int = 42):
        self.n = n
        self.seed = seed

    def generate(self) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
        rng = np.random.default_rng(self.seed)
        risk = rng.beta(2, 5, self.n)  # churn-risk score in [0,1]
        X = pd.DataFrame({
            "risk_score": risk,
            "tenure": rng.integers(0, 72, self.n),
            "monthly_charge": rng.uniform(20, 120, self.n),
        })
        treatment = rng.binomial(1, 0.5, self.n)
        # Retention prob: baseline increases with treatment for high risk
        base_ret = 0.6 - 0.4 * risk
        lift = 0.25 * risk * treatment
        retain = rng.binomial(1, np.clip(base_ret + lift, 0, 1))
        churn = 1 - retain
        return X, treatment, churn

    def run(self) -> dict[str, Any]:
        X, treatment, outcome = self.generate()
        uplift = two_model_uplift(X, treatment, outcome)
        return {
            "synthetic": True,
            "disclaimer": ("SYNTHETIC DATA — illustrative only. The Telco "
                           "dataset has no treatment assignment; these "
                           "results do not represent real retention effects."),
            "mean_uplift": float(np.mean(uplift)),
            "n": self.n,
            "uplift_by_risk_tercile": [
                float(np.mean(uplift[(X.risk_score >= lo) &
                                     (X.risk_score < hi)]))
                for lo, hi in [(0, 1 / 3), (1 / 3, 2 / 3), (2 / 3, 1.0)]
            ],
        }


def estimate_uplift_for_customers(customers: pd.DataFrame,
                                   treatment: np.ndarray,
                                   outcomes: np.ndarray,
                                   churn_probs: np.ndarray,
                                   uplift_threshold: float = 0.05
                                   ) -> list[UpliftEstimate]:
    """Score customers for treatment benefit.

    Requires REAL experimental data (treatment + outcome). Until such data
    exists, callers should pass clearly-labelled synthetic data or abstain.
    """
    scores = two_model_uplift(customers, treatment, outcomes)
    out = []
    ids = customers.get("customerID", pd.Series(
        [f"CUST_{i}" for i in range(len(customers))]))
    for cid, s, p in zip(ids, scores, churn_probs, strict=False):
        if s >= uplift_threshold:
            action = "treat"
        elif s <= -uplift_threshold:
            action = "do_not_treat"
        else:
            action = "insufficient_evidence"
        out.append(UpliftEstimate(
            customer_id=str(cid),
            uplift_score=float(s),
            churn_probability=float(p),
            recommended_action=action,
            confidence="low",
            caveats=["uplift estimates require randomised experiment data; "
                     "current figures are model-based approximations"],
        ))
    return out
