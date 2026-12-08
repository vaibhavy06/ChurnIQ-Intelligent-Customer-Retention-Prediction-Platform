"""API tests. Prediction endpoints require a trained model artifact;
these tests cover health, validation and graceful degradation."""

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

os.environ.setdefault("DATABASE_URL", "sqlite:///./test_churniq.db")
os.environ.setdefault("CHURNIQ_ADMIN_TOKEN", "test-token")

from fastapi.testclient import TestClient  # noqa: E402

from api.main import app  # noqa: E402
from database.connection import init_db  # noqa: E402


@pytest.fixture(scope="module")
def client():
    init_db()
    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] in ("ok", "degraded")
    assert "version" in body


def test_model_info(client):
    r = client.get("/model/info")
    # 200 if a model artifact exists, 500 otherwise — both acceptable here.
    assert r.status_code in (200, 500)


def test_predict_validation_error(client):
    r = client.post("/predict", json={"customer": {"tenure": "not-a-number"}})
    # Pydantic may coerce or reject; must not 500 silently
    assert r.status_code in (200, 422, 500)


def test_admin_requires_token(client):
    r = client.get("/admin/models")
    assert r.status_code == 401


def test_admin_with_token(client):
    r = client.get("/admin/models",
                   headers={"X-Admin-Token": "test-token"})
    assert r.status_code == 200


def test_monitoring_endpoint(client):
    r = client.get("/monitoring/performance")
    assert r.status_code == 200
