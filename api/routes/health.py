"""Health and model-info endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from api.dependencies import get_model
from api.schemas import HealthResponse, ModelInfoResponse
from src.utils.config import get_config

router = APIRouter(tags=["system"])


@router.get("/health", response_model=HealthResponse)
def health():
    cfg = get_config()
    try:
        get_model()
        model_loaded = True
    except Exception:
        model_loaded = False
    return HealthResponse(
        status="ok" if model_loaded else "degraded",
        version=cfg["project"]["version"],
        model_loaded=model_loaded,
        database=cfg["database"]["default_url"].split("://")[0],
    )


@router.get("/model/info", response_model=ModelInfoResponse)
def model_info(model=Depends(get_model)):
    return ModelInfoResponse(
        name=model.get("name", "unknown"),
        version=model.get("version", "unknown"),
        threshold=model.get("threshold", 0.5),
        calibrator=model.get("calibrator", "none"),
        artifact_path=model.get("artifact_path", ""),
    )


@router.get("/metrics")
def metrics():
    """Basic service metrics (extend with prometheus client in production)."""
    from api.dependencies import get_model  # noqa: F401
    try:
        get_model()
        model_ok = True
    except Exception:
        model_ok = False
    return {"model_loaded": model_ok, "uptime_note": "process-local metrics"}
