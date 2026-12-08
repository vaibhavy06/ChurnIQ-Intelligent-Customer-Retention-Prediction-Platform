"""Rule-based retention recommendation engine.

Recommendations are explainable heuristics tied to churn probability,
contract type, tenure, charges and services. They are NOT evidence of
effectiveness — each recommendation carries explicit limitations.
The interface is designed to be extended by uplift modelling later.
"""

from __future__ import annotations

from typing import Any, Protocol

import pandas as pd

from src.utils.config import get_config


class RetentionPolicy(Protocol):
    """Interface for retention policies (rules now, uplift later)."""

    def recommend(self, customer: pd.Series, churn_probability: float,
                  risk_level: str) -> list[dict[str, Any]]: ...


class RuleBasedRetentionPolicy:
    """Explainable rule-based retention recommendations."""

    def __init__(self, config: dict | None = None):
        self.cfg = (config or get_config())["business"]
        self.contact_cost = float(self.cfg.get("cost_of_contact", 20.0))
        self.discount_cost = float(self.cfg.get("cost_of_discount", 100.0))
        self.lift = float(self.cfg.get("expected_retention_lift", 0.15))

    # -- individual rules -------------------------------------------------
    def _month_to_month_offer(self, c: pd.Series, p: float) -> dict | None:
        if c.get("Contract") == "Month-to-month" and p >= 0.5:
            return {
                "intervention": "Evaluate a 12-month contract offer",
                "reason": "Month-to-month contracts are the strongest "
                          "contract-related churn signal in this dataset.",
                "estimated_cost": self.discount_cost,
            }
        return None

    def _pricing_review(self, c: pd.Series, p: float) -> dict | None:
        median_charge = 64.76  # dataset median; documented assumption
        if (pd.to_numeric(c.get("MonthlyCharges", 0), errors="coerce")
                or 0) > median_charge and p >= 0.5:
            return {
                "intervention": "Review pricing and service-value alignment",
                "reason": "Monthly charges are above the dataset median "
                          "while churn risk is elevated.",
                "estimated_cost": self.discount_cost * 0.5,
            }
        return None

    def _onboarding(self, c: pd.Series, p: float) -> dict | None:
        if (pd.to_numeric(c.get("tenure", 99), errors="coerce") or 99) <= 12 \
                and p >= 0.5:
            return {
                "intervention": "Schedule onboarding / customer-success check-in",
                "reason": "Low tenure combined with elevated churn risk "
                          "suggests onboarding friction.",
                "estimated_cost": self.contact_cost,
            }
        return None

    def _support_followup(self, c: pd.Series, p: float) -> dict | None:
        no_support = c.get("TechSupport") == "No" or \
            c.get("OnlineSecurity") == "No"
        if no_support and p >= 0.5:
            return {
                "intervention": "Proactive technical support outreach",
                "reason": "Customer lacks support add-ons and shows elevated "
                          "churn risk.",
                "estimated_cost": self.contact_cost,
            }
        return None

    def _payment_issue(self, c: pd.Series, p: float) -> dict | None:
        if c.get("PaymentMethod") == "Electronic check" and p >= 0.5:
            return {
                "intervention": "Offer automatic payment migration",
                "reason": "Electronic check payment is associated with "
                          "higher churn in exploratory analysis.",
                "estimated_cost": self.contact_cost,
            }
        return None

    RULES = [_month_to_month_offer, _pricing_review, _onboarding,
             _support_followup, _payment_issue]

    def recommend(self, customer: pd.Series, churn_probability: float,
                  risk_level: str) -> list[dict[str, Any]]:
        recs = []
        for rule in self.RULES:
            out = rule(self, customer, churn_probability)
            if out:
                recs.append({
                    "intervention": out["intervention"],
                    "reason": out["reason"],
                    "estimated_cost": out["estimated_cost"],
                    "expected_lift_assumption": self.lift,
                    "evidence": "rule-based heuristic; not experimentally "
                                "validated",
                })
        if not recs and churn_probability >= 0.5:
            recs.append({
                "intervention": "General retention outreach",
                "reason": "Elevated churn probability without a specific "
                          "rule trigger.",
                "estimated_cost": self.contact_cost,
                "expected_lift_assumption": self.lift,
                "evidence": "rule-based heuristic; not experimentally "
                            "validated",
            })
        return recs


def recommend_for_customer(customer: pd.Series | dict,
                           churn_probability: float,
                           risk_level: str,
                           exposure: float = 0.0,
                           policy: RetentionPolicy | None = None) -> dict:
    """Return a structured recommendation payload for one customer."""
    policy = policy or RuleBasedRetentionPolicy()
    cust_series = pd.Series(customer) if not isinstance(customer, pd.Series) \
        else customer
    recs = policy.recommend(cust_series, churn_probability, risk_level)
    for r in recs:
        r["estimated_financial_exposure"] = round(float(exposure), 2)
        r["customer_id"] = cust_series.get("customerID", "UNKNOWN")
        r["churn_probability"] = round(float(churn_probability), 4)
        r["risk_level"] = risk_level
    return {
        "customer_id": cust_series.get("customerID", "UNKNOWN"),
        "churn_probability": round(float(churn_probability), 4),
        "risk_level": risk_level,
        "recommendations": recs,
        "policy": "rule-based",
        "limitations": ("Recommendations are heuristics derived from feature "
                        "associations; they do not estimate causal treatment "
                        "effects. Uplift modelling is required to identify "
                        "who benefits most from an intervention."),
    }
