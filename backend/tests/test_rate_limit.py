"""Rate-limit configuration and client keying (trusted-proxy handling)."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient
from starlette.requests import Request

from app.core.config import get_settings
from app.core.rate_limit import (
    batch_valuation_limit,
    client_address,
    limiter,
    refresh_limit,
    scale_limit,
)


@pytest.fixture
def settings_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[pytest.MonkeyPatch]:
    """Let a test set env vars, rebuilding cached settings before and after."""
    get_settings.cache_clear()
    yield monkeypatch
    monkeypatch.undo()
    get_settings.cache_clear()


def _request(peer: str, forwarded: str | None = None) -> Request:
    headers = [(b"x-forwarded-for", forwarded.encode())] if forwarded else []
    scope = {"type": "http", "client": (peer, 1234), "headers": headers}
    return Request(scope)


def test_scale_limit() -> None:
    assert scale_limit("30/minute", divisor=3) == "10/minute"
    assert scale_limit("10/minute", multiplier=3) == "30/minute"
    assert scale_limit("2/second", divisor=3) == "1/second"


def test_defaults_unchanged() -> None:
    settings = get_settings()
    assert settings.auth_rate_limit == "10/minute"
    assert settings.valuation_rate_limit == "30/minute"
    assert refresh_limit() == "30/minute"
    assert batch_valuation_limit() == "10/minute"
    assert settings.trusted_proxy_hosts == []


def test_configured_limit_is_enforced(
    client: TestClient, settings_env: pytest.MonkeyPatch, car_payload: dict
) -> None:
    settings_env.setenv("VALUATION_RATE_LIMIT", "3/minute")
    get_settings.cache_clear()
    limiter.enabled = True
    limiter.reset()
    try:
        statuses = [
            client.post("/api/v1/valuations", json={"car": car_payload}).status_code
            for _ in range(4)
        ]
    finally:
        limiter.enabled = False
    assert statuses == [200, 200, 200, 429]


def test_forwarded_header_ignored_without_trusted_proxies() -> None:
    assert client_address(_request("203.0.113.9", "1.2.3.4")) == "203.0.113.9"


def test_trusted_proxy_uses_forwarded_client(settings_env: pytest.MonkeyPatch) -> None:
    settings_env.setenv("TRUSTED_PROXY_HOSTS", "10.0.0.0/8")
    get_settings.cache_clear()
    assert client_address(_request("10.0.0.5", "198.51.100.7")) == "198.51.100.7"
    # Multiple proxy hops: the right-most untrusted address is the client.
    assert client_address(_request("10.0.0.5", "6.6.6.6, 198.51.100.7, 10.0.0.9")) == (
        "198.51.100.7"
    )


def test_untrusted_sender_cannot_choose_its_key(settings_env: pytest.MonkeyPatch) -> None:
    settings_env.setenv("TRUSTED_PROXY_HOSTS", "10.0.0.0/8")
    get_settings.cache_clear()
    assert client_address(_request("203.0.113.9", "1.2.3.4")) == "203.0.113.9"
