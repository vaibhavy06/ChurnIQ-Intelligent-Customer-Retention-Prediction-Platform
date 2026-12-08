"""ChurnIQ FastAPI application entry point."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from api.routes import admin, analytics, customers, health, monitoring, predict
from src.utils.config import get_config
from src.utils.logging import get_logger, setup_logging

logger = get_logger(__name__)
setup_logging()


@asynccontextmanager
async def lifespan(app: FastAPI):
    cfg = get_config()
    logger.info("Starting ChurnIQ API v%s", cfg["api"]["version"])
    # Ensure DB schema exists (dev path; production uses Alembic).
    try:
        from database.connection import init_db
        init_db()
    except Exception as exc:
        logger.warning("DB init skipped: %s", exc)
    # Warm the model cache so the first request isn't slow.
    try:
        from api.dependencies import get_model
        get_model()
        logger.info("Model artifact loaded and cached")
    except Exception as exc:
        logger.warning("Model warmup failed (will retry per-request): %s", exc)
    yield
    logger.info("Shutting down ChurnIQ API")


app = FastAPI(
    title="ChurnIQ API",
    version=get_config()["api"]["version"],
    description="Intelligent Customer Retention & Prediction Platform",
    lifespan=lifespan,
)

# CORS: comma-separated allowlist via CHURNIQ_CORS_ORIGINS env var.
# Defaults cover local dev only — never wildcard in production.
_cors_origins = [o.strip() for o in os.environ.get(
    "CHURNIQ_CORS_ORIGINS",
    "http://localhost:3000,http://localhost:8501,http://127.0.0.1:8501",
).split(",") if o.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    logger.exception("Unhandled error on %s %s", request.method, request.url.path)
    return JSONResponse(status_code=500,
                        content={"detail": "Internal server error",
                                 "error_type": type(exc).__name__})


app.include_router(health.router)
app.include_router(predict.router)
app.include_router(customers.router)
app.include_router(monitoring.router)
app.include_router(analytics.router)
app.include_router(admin.router)
