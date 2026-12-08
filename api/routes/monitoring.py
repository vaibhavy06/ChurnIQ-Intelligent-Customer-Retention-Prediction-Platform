"""Monitoring endpoints."""

from __future__ import annotations

import pandas as pd
from fastapi import APIRouter, Depends
from sqlalchemy import select
from sqlalchemy.orm import Session

from api.dependencies import get_db, get_model
from database.models import MonitoringReport
from src.data.ingestion import load_dataset
from src.data.preprocessing import clean_dataframe
from src.features.engineering import engineer_features
from src.models.predict import predict_proba
from src.monitoring import (
    alerts_from_reports,
    feature_drift,
    list_alerts,
    missing_value_report,
    prediction_drift,
)
from src.utils.logging import get_logger

router = APIRouter(prefix="/monitoring", tags=["monitoring"])
logger = get_logger(__name__)


def _reference_frame() -> pd.DataFrame:
    raw = clean_dataframe(load_dataset())
    return engineer_features(raw)


@router.get("/drift")
def drift_report(session: Session = Depends(get_db),
                 model=Depends(get_model)):
    """Compute drift between the reference dataset and a 'current' window.

    Since the Telco dataset is static, the current window defaults to a
    held-out slice of the same data — results illustrate the pipeline, not
    live production drift.
    """
    try:
        ref = _reference_frame()
        # Simulate a current window: last 20% of rows (documented limitation).
        current = ref.tail(max(1, int(len(ref) * 0.2)))
        data_rep = feature_drift(ref.head(int(len(ref) * 0.8)), current)

        ref_probs = predict_proba(model, ref.head(500))
        cur_probs = predict_proba(model, current.head(500))
        pred_rep = prediction_drift(ref_probs, cur_probs)
        miss_rep = missing_value_report(current)

        reports = [data_rep, pred_rep]
        alerts = alerts_from_reports(*reports)
        for rep in reports + [miss_rep]:
            session.add(MonitoringReport(
                report_type=rep.get("drift_type", "missing_values"),
                status=rep.get("status", "ok"),
                payload=rep,
            ))
        return {"data_drift": data_rep, "prediction_drift": pred_rep,
                "missing_values": miss_rep, "alerts": alerts}
    except Exception as exc:
        logger.exception("Drift report failed")
        return {"error": str(exc), "status": "unavailable"}


@router.get("/performance")
def performance_report(session: Session = Depends(get_db)):
    """Return latest stored monitoring reports."""
    rows = session.execute(
        select(MonitoringReport)
        .order_by(MonitoringReport.created_at.desc()).limit(50)
    ).scalars().all()
    return {
        "reports": [
            {"id": r.id, "type": r.report_type, "status": r.status,
             "created_at": r.created_at.isoformat(), "payload": r.payload}
            for r in rows],
        "alerts": list_alerts(50),
        "note": ("Concept drift requires labelled post-deployment data; the "
                 "static Telco dataset cannot support it."),
    }
