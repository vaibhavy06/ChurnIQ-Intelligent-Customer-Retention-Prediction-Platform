"""Retraining trigger framework.

Encodes the policy: drift/performance alerts may *propose* retraining,
but promotion of a new model requires the validation checks in
``configs/config.yaml`` -> ``promotion``. A challenger never replaces the
champion automatically.
"""

from __future__ import annotations

from typing import Any

from src.utils.config import get_config
from src.utils.logging import get_logger

logger = get_logger(__name__)


def should_retrain(monitoring_reports: list[dict[str, Any]]) -> dict[str, Any]:
    """Decide whether retraining is warranted based on reports."""
    reasons = []
    for rep in monitoring_reports:
        if rep.get("status") == "alert":
            reasons.append(rep.get("drift_type") or rep.get("source", "unknown"))
    return {
        "retrain_recommended": len(reasons) > 0,
        "reasons": reasons,
        "note": ("Retraining proposal only. Promotion requires passing "
                 "validation checks and manual approval."),
    }


def evaluate_promotion(challenger_metrics: dict[str, float],
                       champion_metrics: dict[str, float] | None = None
                       ) -> dict[str, Any]:
    """Check whether a challenger meets promotion criteria.

    Criteria come from config.promotion. Champion metrics are compared
    when available; a challenger must beat the champion on PR-AUC or ROC-AUC
    to be promoted.
    """
    rules = get_config().get("promotion", {})
    checks = {
        "min_roc_auc": challenger_metrics.get("roc_auc", 0)
        >= rules.get("min_roc_auc", 0.80),
        "min_pr_auc": challenger_metrics.get("pr_auc", 0)
        >= rules.get("min_pr_auc", 0.60),
        "max_brier": challenger_metrics.get("brier", 1)
        <= rules.get("max_brier", 0.25),
    }
    if champion_metrics:
        checks["beats_champion_pr_auc"] = (
            challenger_metrics.get("pr_auc", 0)
            >= champion_metrics.get("pr_auc", 0))
        checks["beats_champion_roc_auc"] = (
            challenger_metrics.get("roc_auc", 0)
            >= champion_metrics.get("roc_auc", 0))
    approved = all(checks.values())
    return {
        "approved": approved,
        "checks": checks,
        "challenger_metrics": challenger_metrics,
        "champion_metrics": champion_metrics,
        "rollback_supported": True,
        "note": "Promotion requires all checks to pass; rollback keeps the "
                "previous champion artifact available.",
    }
