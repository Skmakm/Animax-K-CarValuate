"""Health and readiness endpoint tests."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.services import model_runtime


def test_health_ok(client: TestClient) -> None:
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["service"] == "carvaluate-api"
    assert "version" in body


def test_ready_ok(client: TestClient) -> None:
    response = client.get("/api/v1/ready")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["database"] == "ok"
    assert body["model"] == "ok"


def test_ready_503_when_model_unavailable(client: TestClient, monkeypatch) -> None:
    monkeypatch.setattr(model_runtime, "_artifact", None)
    monkeypatch.setattr(model_runtime, "_load_error", "Model artifact not found")
    response = client.get("/api/v1/ready")
    assert response.status_code == 503
    body = response.json()
    assert body["model"] != "ok"


def test_request_id_echoed(client: TestClient) -> None:
    response = client.get("/api/v1/health", headers={"X-Request-ID": "abc123"})
    assert response.headers["X-Request-ID"] == "abc123"


def test_request_id_generated(client: TestClient) -> None:
    response = client.get("/api/v1/health")
    assert len(response.headers["X-Request-ID"]) > 0


def test_unknown_route_problem_details(client: TestClient) -> None:
    response = client.get("/api/v1/does-not-exist")
    assert response.status_code in (404, 405)
    body = response.json()
    assert {"type", "title", "status", "detail"} <= set(body)


def test_openapi_docs_available(client: TestClient) -> None:
    docs = client.get("/docs")
    redoc = client.get("/redoc")
    spec = client.get("/openapi.json")
    assert docs.status_code == 200 and "swagger" in docs.text.lower()
    assert redoc.status_code == 200
    assert spec.status_code == 200
    paths = spec.json()["paths"]
    for path in [
        "/api/v1/auth/register",
        "/api/v1/auth/login",
        "/api/v1/auth/refresh",
        "/api/v1/valuations",
        "/api/v1/valuations/batch",
        "/api/v1/valuations/history",
        "/api/v1/valuations/{quote_id}",
        "/api/v1/health",
        "/api/v1/ready",
    ]:
        assert path in paths, f"missing {path} in OpenAPI spec"
