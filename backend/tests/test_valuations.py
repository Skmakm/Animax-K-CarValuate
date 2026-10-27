"""Valuation endpoint tests: prediction shape, validation, batch, rate limit."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.core.rate_limit import limiter


def test_valuation_success(client: TestClient, car_payload: dict) -> None:
    response = client.post("/api/v1/valuations", json={"car": car_payload, "save": False})
    assert response.status_code == 200
    body = response.json()
    valuation = body["valuation"]
    assert valuation["price"] > 0
    assert 0 < valuation["price_low"] <= valuation["price"] <= valuation["price_high"]
    assert valuation["currency"] == "USD"
    assert valuation["model_version"]
    assert len(valuation["attributions"]) >= 1
    assert all(a["impact"] >= 0 for a in valuation["attributions"])
    assert body["quote_id"] is None


def test_valuation_invalid_year(client: TestClient, car_payload: dict) -> None:
    car_payload["year"] = 1899
    response = client.post("/api/v1/valuations", json={"car": car_payload})
    assert response.status_code == 422
    errors = response.json()["errors"]
    assert any(e["field"].endswith("year") for e in errors)


def test_valuation_negative_mileage(client: TestClient, car_payload: dict) -> None:
    car_payload["mileage"] = -10
    response = client.post("/api/v1/valuations", json={"car": car_payload})
    assert response.status_code == 422
    assert any(e["field"].endswith("mileage") for e in response.json()["errors"])


def test_valuation_non_numeric_year(client: TestClient, car_payload: dict) -> None:
    payload = {"car": {**car_payload, "year": "twenty-twenty"}}
    response = client.post("/api/v1/valuations", json=payload)
    assert response.status_code == 422
    assert any(e["field"].endswith("year") for e in response.json()["errors"])


def test_valuation_invalid_fuel_type(client: TestClient, car_payload: dict) -> None:
    car_payload["fuel_type"] = "Plutonium"
    response = client.post("/api/v1/valuations", json={"car": car_payload})
    assert response.status_code == 422


def test_valuation_save_creates_quote_for_authenticated_user(
    client: TestClient, car_payload: dict, auth_headers: dict[str, str]
) -> None:
    response = client.post(
        "/api/v1/valuations", json={"car": car_payload, "save": True}, headers=auth_headers
    )
    assert response.status_code == 200
    quote_id = response.json()["quote_id"]
    assert quote_id is not None

    history = client.get("/api/v1/valuations/history", headers=auth_headers)
    assert history.status_code == 200
    assert history.json()["total"] == 1


def test_valuation_save_without_auth_does_not_persist(
    client: TestClient, car_payload: dict
) -> None:
    response = client.post("/api/v1/valuations", json={"car": car_payload, "save": True})
    assert response.status_code == 200
    assert response.json()["quote_id"] is None


def test_valuation_unauthenticated_allowed(client: TestClient, car_payload: dict) -> None:
    response = client.post("/api/v1/valuations", json={"car": car_payload})
    assert response.status_code == 200


def test_batch_valuation(client: TestClient, car_payload: dict) -> None:
    cars = [{**car_payload, "mileage": 10000 * (i + 1), "year": 2015 + i} for i in range(10)]
    response = client.post("/api/v1/valuations/batch", json={"cars": cars})
    assert response.status_code == 200
    results = response.json()["results"]
    assert len(results) == 10
    for r in results:
        assert 0 < r["price_low"] <= r["price"] <= r["price_high"]


def test_batch_over_limit_rejected(client: TestClient, car_payload: dict) -> None:
    cars = [dict(car_payload) for _ in range(51)]
    response = client.post("/api/v1/valuations/batch", json={"cars": cars})
    assert response.status_code == 422
    assert any("cars" in e["field"] for e in response.json()["errors"])


def test_batch_empty_rejected(client: TestClient) -> None:
    response = client.post("/api/v1/valuations/batch", json={"cars": []})
    assert response.status_code == 422


def test_rate_limit_returns_429_with_retry_after(client: TestClient, car_payload: dict) -> None:
    limiter.enabled = True
    limiter.reset()
    try:
        statuses = []
        for _ in range(32):
            r = client.post("/api/v1/valuations", json={"car": car_payload})
            statuses.append(r.status_code)
        assert 429 in statuses
        limited = [s for s in statuses if s == 429]
        assert limited, "expected at least one 429"
        assert "Retry-After" in client.post("/api/v1/valuations", json={"car": car_payload}).headers
    finally:
        limiter.enabled = False


def test_prediction_sensible_ordering(client: TestClient, car_payload: dict) -> None:
    old = client.post("/api/v1/valuations", json={"car": car_payload}).json()
    newer = client.post(
        "/api/v1/valuations",
        json={"car": {**car_payload, "year": car_payload["year"] + 5, "mileage": 0}},
    ).json()
    assert newer["valuation"]["price"] >= old["valuation"]["price"]
