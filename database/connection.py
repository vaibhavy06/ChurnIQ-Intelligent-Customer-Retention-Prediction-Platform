"""Database connection management.

Uses DATABASE_URL from env/config; defaults to local SQLite so the app
runs without external services. Tests can override with an in-memory DB.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from src.utils.config import get_config
from src.utils.logging import get_logger

logger = get_logger(__name__)

_engine = None
_SessionLocal: sessionmaker | None = None


def get_engine(url: str | None = None):
    global _engine
    if _engine is None:
        url = url or get_config()["database"]["default_url"]
        connect_args: dict = {}
        if url.startswith("sqlite"):
            connect_args["check_same_thread"] = False
        elif url.startswith("postgres") and "sslmode" not in url:
            # Neon and most managed Postgres require SSL.
            connect_args["sslmode"] = "require"
        _engine = create_engine(url, connect_args=connect_args,
                                pool_pre_ping=True)
        logger.info("DB engine created for %s", url.split("@")[0])
    return _engine


def get_session_factory() -> sessionmaker:
    global _SessionLocal
    if _SessionLocal is None:
        _SessionLocal = sessionmaker(bind=get_engine(), expire_on_commit=False)
    return _SessionLocal


def init_db(url: str | None = None) -> None:
    """Create tables (dev/test path). For production use Alembic migrations."""
    from database.models import Base
    Base.metadata.create_all(get_engine(url))


@contextmanager
def session_scope() -> Iterator[Session]:
    session = get_session_factory()()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
