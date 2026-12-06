"""Auth flow tests: register, login, refresh rotation, protected endpoints."""

from __future__ import annotations

from fastapi.testclient import TestClient
from sqlalchemy import select

from app.db.models import User
from app.db.session import SessionLocal

REGISTER = {
    "name": "Alice",
    "email": "alice@example.com",
    "password": "Passw0rd!",
}


def test_register_creates_user_with_bcrypt_hash(client: TestClient) -> None:
    response = client.post("/api/v1/auth/register", json=REGISTER)
    assert response.status_code == 201
    body = response.json()
    assert body["email"] == "alice@example.com"
    assert "password" not in body
    assert "hashed_password" not in body

    with SessionLocal() as db:
        user = db.scalar(select(User).where(User.email == "alice@example.com"))
        assert user is not None
        assert user.hashed_password.startswith("$2")


def test_register_duplicate_email_conflict(client: TestClient) -> None:
    client.post("/api/v1/auth/register", json=REGISTER)
    response = client.post("/api/v1/auth/register", json=REGISTER)
    assert response.status_code == 409
    body = response.json()
    assert body["title"] == "Conflict"


def test_register_validation_short_password(client: TestClient) -> None:
    response = client.post(
        "/api/v1/auth/register",
        json={"name": "A", "email": "a@b.co", "password": "short"},
    )
    assert response.status_code == 422
    fields = [e["field"] for e in response.json()["errors"]]
    assert "password" in fields


def test_login_success(client: TestClient) -> None:
    client.post("/api/v1/auth/register", json=REGISTER)
    response = client.post(
        "/api/v1/auth/login",
        json={"email": "alice@example.com", "password": "Passw0rd!"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["token_type"] == "bearer"
    assert body["access_token"]
    assert body["refresh_token"]
    assert body["expires_in"] > 0


def test_login_wrong_password_generic_401(client: TestClient) -> None:
    client.post("/api/v1/auth/register", json=REGISTER)
    response = client.post(
        "/api/v1/auth/login",
        json={"email": "alice@example.com", "password": "WrongPass1!"},
    )
    assert response.status_code == 401
    assert response.json()["title"] == "Unauthorized"


def test_login_unknown_email_same_401(client: TestClient) -> None:
    response = client.post(
        "/api/v1/auth/login",
        json={"email": "ghost@example.com", "password": "Whatever1!"},
    )
    assert response.status_code == 401


def test_refresh_rotation_and_replay_detection(client: TestClient) -> None:
    client.post("/api/v1/auth/register", json=REGISTER)
    login = client.post(
        "/api/v1/auth/login",
        json={"email": "alice@example.com", "password": "Passw0rd!"},
    ).json()

    first = client.post("/api/v1/auth/refresh", json={"refresh_token": login["refresh_token"]})
    assert first.status_code == 200
    rotated = first.json()
    assert rotated["access_token"] != login["access_token"]

    replay = client.post("/api/v1/auth/refresh", json={"refresh_token": login["refresh_token"]})
    assert replay.status_code == 401

    used_rotated = client.post(
        "/api/v1/auth/refresh", json={"refresh_token": rotated["refresh_token"]}
    )
    assert used_rotated.status_code == 401


def test_refresh_invalid_token(client: TestClient) -> None:
    response = client.post("/api/v1/auth/refresh", json={"refresh_token": "n" * 40})
    assert response.status_code == 401


def test_me_requires_token(client: TestClient) -> None:
    response = client.get("/api/v1/auth/me")
    assert response.status_code == 401
    assert response.headers.get("WWW-Authenticate") == "Bearer"


def test_me_with_token(client: TestClient, auth_headers: dict[str, str]) -> None:
    response = client.get("/api/v1/auth/me", headers=auth_headers)
    assert response.status_code == 200
    assert response.json()["email"] == "user@example.com"


def test_me_with_garbage_token(client: TestClient) -> None:
    response = client.get("/api/v1/auth/me", headers={"Authorization": "Bearer not.a.jwt"})
    assert response.status_code == 401


def test_logout_revokes_refresh_tokens(client: TestClient) -> None:
    client.post("/api/v1/auth/register", json=REGISTER)
    login = client.post(
        "/api/v1/auth/login",
        json={"email": "alice@example.com", "password": "Passw0rd!"},
    ).json()
    headers = {"Authorization": f"Bearer {login['access_token']}"}

    response = client.post("/api/v1/auth/logout", headers=headers)
    assert response.status_code == 204
    assert response.content == b""

    replay = client.post("/api/v1/auth/refresh", json={"refresh_token": login["refresh_token"]})
    assert replay.status_code == 401


def test_logout_revokes_every_session(client: TestClient) -> None:
    client.post("/api/v1/auth/register", json=REGISTER)
    credentials = {"email": "alice@example.com", "password": "Passw0rd!"}
    first = client.post("/api/v1/auth/login", json=credentials).json()
    second = client.post("/api/v1/auth/login", json=credentials).json()

    response = client.post(
        "/api/v1/auth/logout",
        headers={"Authorization": f"Bearer {first['access_token']}"},
    )
    assert response.status_code == 204

    for tokens in (first, second):
        refresh = client.post(
            "/api/v1/auth/refresh", json={"refresh_token": tokens["refresh_token"]}
        )
        assert refresh.status_code == 401


def test_logout_without_refresh_tokens_is_204(
    client: TestClient, auth_headers: dict[str, str]
) -> None:
    client.post("/api/v1/auth/logout", headers=auth_headers)
    response = client.post("/api/v1/auth/logout", headers=auth_headers)
    assert response.status_code == 204


def test_logout_requires_token_and_revokes_nothing(client: TestClient) -> None:
    client.post("/api/v1/auth/register", json=REGISTER)
    login = client.post(
        "/api/v1/auth/login",
        json={"email": "alice@example.com", "password": "Passw0rd!"},
    ).json()

    response = client.post("/api/v1/auth/logout")
    assert response.status_code == 401

    refresh = client.post("/api/v1/auth/refresh", json={"refresh_token": login["refresh_token"]})
    assert refresh.status_code == 200
