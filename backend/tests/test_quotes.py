"""Quote history tests: persistence, isolation, pagination, detail access."""

from __future__ import annotations

from fastapi.testclient import TestClient


def _register_and_login(client: TestClient, email: str) -> dict[str, str]:
    client.post(
        "/api/v1/auth/register",
        json={"name": "User", "email": email, "password": "Passw0rd!"},
    )
    token = client.post(
        "/api/v1/auth/login", json={"email": email, "password": "Passw0rd!"}
    ).json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


def _save_quote(client: TestClient, headers: dict[str, str], mileage: int) -> int:
    car = {
        "make": "Honda",
        "model": "Civic",
        "year": 2019,
        "mileage": mileage,
        "fuel_type": "Petrol",
        "transmission": "Manual",
        "body_type": "Sedan",
        "engine_capacity": 1.6,
        "owner_count": 2,
    }
    response = client.post("/api/v1/valuations", json={"car": car, "save": True}, headers=headers)
    return response.json()["quote_id"]


def test_history_requires_auth(client: TestClient) -> None:
    response = client.get("/api/v1/valuations/history")
    assert response.status_code == 401


def test_history_lists_own_quotes_newest_first(
    client: TestClient, auth_headers: dict[str, str]
) -> None:
    _save_quote(client, auth_headers, 10000)
    _save_quote(client, auth_headers, 50000)
    _save_quote(client, auth_headers, 30000)

    response = client.get("/api/v1/valuations/history", headers=auth_headers)
    assert response.status_code == 200
    body = response.json()
    assert body["total"] == 3
    assert len(body["items"]) == 3
    assert body["items"][0]["mileage"] == 30000


def test_history_pagination(client: TestClient, auth_headers: dict[str, str]) -> None:
    for mileage in range(10000, 60000, 10000):
        _save_quote(client, auth_headers, mileage)

    page1 = client.get(
        "/api/v1/valuations/history", params={"limit": 2, "offset": 0}, headers=auth_headers
    ).json()
    page2 = client.get(
        "/api/v1/valuations/history", params={"limit": 2, "offset": 2}, headers=auth_headers
    ).json()
    assert page1["total"] == 5 and len(page1["items"]) == 2
    assert page2["total"] == 5 and len(page2["items"]) == 2
    ids1 = {item["id"] for item in page1["items"]}
    ids2 = {item["id"] for item in page2["items"]}
    assert ids1.isdisjoint(ids2)


def test_history_isolated_between_users(client: TestClient) -> None:
    headers_a = _register_and_login(client, "a@example.com")
    headers_b = _register_and_login(client, "b@example.com")
    _save_quote(client, headers_a, 12000)

    history_b = client.get("/api/v1/valuations/history", headers=headers_b).json()
    assert history_b["total"] == 0

    history_a = client.get("/api/v1/valuations/history", headers=headers_a).json()
    assert history_a["total"] == 1


def test_quote_detail_owner_and_isolation(client: TestClient) -> None:
    headers_a = _register_and_login(client, "owner@example.com")
    headers_b = _register_and_login(client, "intruder@example.com")
    quote_id = _save_quote(client, headers_a, 15000)

    ok = client.get(f"/api/v1/valuations/{quote_id}", headers=headers_a)
    assert ok.status_code == 200
    assert ok.json()["mileage"] == 15000

    foreign = client.get(f"/api/v1/valuations/{quote_id}", headers=headers_b)
    assert foreign.status_code == 404

    missing = client.get("/api/v1/valuations/999999", headers=headers_a)
    assert missing.status_code == 404
