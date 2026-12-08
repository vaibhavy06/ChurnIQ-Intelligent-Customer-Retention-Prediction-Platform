"""Estimated Customer Lifetime Value.

Transparent baseline CLV: expected remaining lifetime months discounted
monthly revenue net of gross margin. This is a *heuristic estimate*,
not empirically validated CLV.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.utils.config import get_config


def _annuity_factor(monthly_rate: float, months: float,
                    discount_rate: float) -> float:
    """Present value of 1 unit/month for ``months`` at monthly discount."""
    if months <= 0:
        return 0.0
    r = discount_rate / 12.0
    if r == 0:
        return months
    return (1 - (1 + r) ** (-months)) / r


def estimate_clv(df: pd.DataFrame,
                 monthly_revenue_col: str = "MonthlyCharges",
                 tenure_col: str = "tenure",
                 config: dict[str, Any] | None = None) -> pd.DataFrame:
    """Estimate CLV and financial exposure per customer.

    Returns a DataFrame with:
      - estimated_customer_value : discounted contribution over expected
        remaining lifetime (monthly_revenue * margin * annuity factor)
      - estimated_future_revenue  : undiscounted revenue over lifetime
      - monthly_contribution      : revenue * margin per month
      - potential_financial_exposure : estimated_customer_value * churn_probability
        (churn_probability must already be present in ``df``)
    """
    cfg = (config or get_config()["clv"])
    months = float(cfg.get("expected_remaining_lifetime_months", 24.0))
    margin = float(cfg.get("gross_margin", 0.45))
    discount = float(cfg.get("discount_rate", 0.05))

    revenue = pd.to_numeric(df[monthly_revenue_col], errors="coerce").fillna(0.0)
    tenure = pd.to_numeric(df.get(tenure_col, 0), errors="coerce").fillna(0.0)

    factor = _annuity_factor(1.0, months, discount)
    monthly_contribution = revenue * margin

    out = pd.DataFrame(index=df.index)
    out["monthly_revenue"] = revenue.round(2)
    out["tenure_months"] = tenure
    out["monthly_contribution"] = monthly_contribution.round(2)
    out["estimated_future_revenue"] = (revenue * months).round(2)
    out["estimated_customer_value"] = (monthly_contribution * factor).round(2)

    if "churn_probability" in df.columns:
        out["potential_financial_exposure"] = (
            out["estimated_customer_value"] *
            df["churn_probability"].astype(float)
        ).round(2)
    else:
        out["potential_financial_exposure"] = None

    out["clv_assumptions"] = (
        f"remaining_lifetime={months}m, margin={margin}, "
        f"discount={discount}/yr; heuristic estimate, not validated CLV"
    )
    return out


def portfolio_exposure(clv_df: pd.DataFrame) -> dict[str, float]:
    """Aggregate exposure metrics for a portfolio."""
    exposure = pd.to_numeric(clv_df.get("potential_financial_exposure"),
                             errors="coerce")
    return {
        "total_estimated_value": float(
            pd.to_numeric(clv_df.get("estimated_customer_value"),
                          errors="coerce").sum()),
        "total_revenue_at_risk": float(exposure.sum()),
        "high_risk_exposure": float(
            exposure[clv_df.get("risk_level", pd.Series("LOW", index=clv_df.index))
                    == "HIGH"].sum())
        if "risk_level" in clv_df.columns else float("nan"),
        "customers": int(len(clv_df)),
    }
