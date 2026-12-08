"""Alert generation and persistence for monitoring events."""

from __future__ import annotations

import json
import time
from typing import Any

from src.utils.config import PROJECT_ROOT

ALERTS_PATH = PROJECT_ROOT / "artifacts" / "monitoring" / "alerts.jsonl"


def _ensure_dir() -> None:
    ALERTS_PATH.parent.mkdir(parents=True, exist_ok=True)


def emit_alert(source: str, severity: str, message: str,
               details: dict[str, Any] | None = None) -> dict[str, Any]:
    """Record a monitoring alert (append-only JSONL history)."""
    _ensure_dir()
    alert = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "source": source,
        "severity": severity,
        "message": message,
        "details": details or {},
    }
    with ALERTS_PATH.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(alert) + "\n")
    return alert


def list_alerts(limit: int = 100) -> list[dict[str, Any]]:
    if not ALERTS_PATH.exists():
        return []
    lines = ALERTS_PATH.read_text(encoding="utf-8").strip().splitlines()
    return [json.loads(line) for line in lines[-limit:]]


def alerts_from_reports(*reports: dict[str, Any]) -> list[dict[str, Any]]:
    """Convert drift/performance report dicts into alerts."""
    alerts = []
    for rep in reports:
        if rep.get("status") == "alert":
            if rep.get("drift_type") == "data_drift":
                feats = [f["feature"] for f in rep.get("features", [])
                         if f.get("status") == "alert"]
                alerts.append(emit_alert(
                    "data_drift", "warning",
                    f"Feature drift detected in {len(feats)} columns",
                    {"features": feats}))
            elif rep.get("drift_type") == "prediction_drift":
                alerts.append(emit_alert(
                    "prediction_drift", "warning",
                    f"Prediction distribution drift (PSI={rep.get('psi'):.3f})",
                    rep))
            elif rep.get("drift_type") == "concept_drift":
                alerts.append(emit_alert(
                    "concept_drift", "critical",
                    "Model performance degradation on labelled window",
                    rep))
            elif rep.get("status") == "alert" and "metrics" in rep:
                alerts.append(emit_alert(
                    "performance", "warning",
                    f"AUC drop {rep.get('auc_drop', 0):.3f} exceeds threshold",
                    rep))
        if rep.get("status") == "insufficient_data":
            alerts.append(emit_alert(
                "monitoring", "info",
                rep.get("reason", "Insufficient data for drift check"), rep))
    return alerts
