"""Shared pytest fixtures: isolated SQLite DB + app client with model loaded."""

from __future__ import annotations

import os
import tempfile
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

os.environ.setdefault("SECRET_KEY", "test-secret-key-not-for-production")
os.environ.setdefault("ENV", "local")

_tmp_dir = tempfile.mkdtemp(prefix="carvaluate-tests-")
os.environ["DATABASE_URL"] = f"sqlite:///{_tmp_dir}/test.db"

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
os.environ.setdefault("ML_MODEL_PATH", str(REPO_ROOT / "ml" / "models" / "latest.joblib"))

from app.core.rate_limit import limiter  # noqa: E402
from app.db.session import Base, engine  # noqa: E402
from app.main import app  # noqa: E402
from app.services import model_runtime  # noqa: E402


@pytest.fixture(autouse=True)
def _clean_db() -> Iterator[None]:
    """Fresh schema for every test."""
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    yield


@pytest.fixture(autouse=True)
def _rate_limit_off() -> Iterator[None]:
    """Disable rate limits by default; the rate-limit test re-enables them."""
    limiter.reset()
    limiter.enabled = False
    yield
    limiter.enabled = True


@pytest.fixture(scope="session")
def client() -> Iterator[TestClient]:
    """App client; entering context runs lifespan (model load)."""
    with TestClient(app) as test_client:
        assert model_runtime.model_status() == "ok"
        yield test_client


@pytest.fixture
def car_payload() -> dict[str, object]:
    """A valid car input."""
    return {
        "make": "Toyota",
        "model": "Corolla",
        "year": 2020,
        "mileage": 40000,
        "fuel_type": "Petrol",
        "transmission": "Automatic",
        "body_type": "Sedan",
        "engine_capacity": 1.8,
        "owner_count": 1,
    }


@pytest.fixture
def auth_headers(client: TestClient) -> dict[str, str]:
    """Register + login; return Authorization header."""
    client.post(
        "/api/v1/auth/register",
        json={"name": "Test", "email": "user@example.com", "password": "Passw0rd!"},
    )
    response = client.post(
        "/api/v1/auth/login",
        json={"email": "user@example.com", "password": "Passw0rd!"},
    )
    token = response.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}
