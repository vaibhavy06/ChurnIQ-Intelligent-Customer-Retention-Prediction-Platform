"""FastAPI dependency providers (DB sessions, model loading, auth)."""

from __future__ import annotations

import os
from typing import Any

from fastapi import Header, HTTPException, status
from sqlalchemy.orm import Session

from database.connection import get_session_factory
from src.utils.logging import get_logger

logger = get_logger(__name__)


def get_db() -> Session:
    """Yield a SQLAlchemy session per request."""
    session = get_session_factory()()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def verify_admin_token(x_admin_token: str | None = Header(default=None)) -> None:
    """Protect admin endpoints with a bearer-style token."""
    expected = os.environ.get("CHURNIQ_ADMIN_TOKEN")
    if not expected:
        # Fail closed in production-like envs; allow in dev when unset.
        if os.environ.get("ENV", "development") == "production":
            raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE,
                                "Admin token not configured")
        return
    if x_admin_token != expected:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid admin token")


_MODEL_CACHE: dict[str, Any] = {}


def get_model():
    """Load (and cache) the active model artifact."""
    if "model" not in _MODEL_CACHE:
        from src.models.predict import load_model
        _MODEL_CACHE["model"] = load_model()
    return _MODEL_CACHE["model"]
