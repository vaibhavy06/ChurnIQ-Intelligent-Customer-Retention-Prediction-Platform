"""Admin endpoints (protected by CHURNIQ_ADMIN_TOKEN)."""

from __future__ import annotations

import subprocess
import sys

from fastapi import APIRouter, Depends

from api.dependencies import verify_admin_token
from src.models.predict import list_artifacts
from src.monitoring.retraining import should_retrain
from src.utils.config import PROJECT_ROOT
from src.utils.logging import get_logger

router = APIRouter(prefix="/admin", tags=["admin"],
                   dependencies=[Depends(verify_admin_token)])
logger = get_logger(__name__)


@router.get("/models")
def list_models():
    return {"models": list_artifacts()}


@router.post("/retrain")
def retrain():
    """Trigger a retraining run.

    Runs the training pipeline in a subprocess so the API stays responsive.
    Promotion is NOT automatic — results must pass validation checks.
    """
    cmd = [sys.executable, "-m", "src.models.train", "--models", "all",
           "--n-trials", "15"]
    try:
        proc = subprocess.run(
            cmd, cwd=PROJECT_ROOT, capture_output=True, text=True,
            timeout=3600)
        return {
            "status": "completed" if proc.returncode == 0 else "failed",
            "returncode": proc.returncode,
            "tail": (proc.stdout + proc.stderr)[-4000:],
            "note": "Retraining complete. Review reports/ and promote "
                    "manually — challengers never auto-replace the champion.",
        }
    except Exception as exc:
        logger.exception("Retrain failed")
        return {"status": "error", "detail": str(exc)}


@router.get("/retrain/status")
def retrain_status():
    decision = should_retrain([])
    return {"retrain_recommended": decision["retrain_recommended"],
            "reasons": decision["reasons"], "note": decision["note"]}
