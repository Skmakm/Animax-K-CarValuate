"""Health (liveness) and readiness endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Response, status
from sqlalchemy import text

from app.db.session import engine
from app.services import model_runtime

router = APIRouter(tags=["health"])

SERVICE_NAME = "carvaluate-api"
API_VERSION = "0.1.0"


@router.get("/health", summary="Liveness probe")
def health() -> dict[str, str]:
    """Return service identity. Never touches dependencies."""
    return {"status": "ok", "service": SERVICE_NAME, "version": API_VERSION}


@router.get("/ready", summary="Readiness probe")
def ready(response: Response) -> dict[str, str]:
    """Verify database connectivity and model availability."""
    checks: dict[str, str] = {}
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        checks["database"] = "ok"
    except Exception:
        checks["database"] = "unreachable"

    checks["model"] = model_runtime.model_status()

    if any(value != "ok" for value in checks.values()):
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        checks["status"] = "unavailable"
        return checks
    checks["status"] = "ok"
    return checks
