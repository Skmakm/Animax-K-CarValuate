"""Rate limiting via slowapi (per-process storage).

Limits are read from settings at request time (``AUTH_RATE_LIMIT``,
``VALUATION_RATE_LIMIT``), so operators can tune them per environment without
code changes. Clients are keyed by IP address; ``X-Forwarded-For`` is honoured
only when the direct peer is a configured trusted proxy, so an arbitrary caller
cannot pick its own rate-limit bucket by sending a forged header.
"""

from __future__ import annotations

import ipaddress
from functools import lru_cache

from slowapi import Limiter
from starlette.requests import Request

from app.core.config import get_settings

_Network = ipaddress.IPv4Network | ipaddress.IPv6Network


@lru_cache(maxsize=8)
def _parse_networks(raw: tuple[str, ...]) -> tuple[_Network, ...]:
    return tuple(ipaddress.ip_network(entry, strict=False) for entry in raw)


def _is_trusted(address: str, networks: tuple[_Network, ...]) -> bool:
    try:
        ip = ipaddress.ip_address(address)
    except ValueError:
        return False
    return any(ip in network for network in networks)


def client_address(request: Request) -> str:
    """Resolve the client IP used for rate limiting.

    Walks ``X-Forwarded-For`` from the right (the hop closest to us) and returns
    the first address that is not a trusted proxy. Without a trusted direct
    peer the header is ignored entirely.
    """
    peer = request.client.host if request.client else "unknown"
    networks = _parse_networks(tuple(get_settings().trusted_proxy_hosts))
    if not networks or not _is_trusted(peer, networks):
        return peer
    forwarded = request.headers.get("x-forwarded-for", "")
    hops = [hop.strip() for hop in forwarded.split(",") if hop.strip()]
    for hop in reversed(hops):
        if not _is_trusted(hop, networks):
            return hop
    return hops[0] if hops else peer


def _client_key(request: Request) -> str:
    """Key by client address; indirection point for future user-based keys."""
    return client_address(request)


def scale_limit(limit: str, divisor: int = 1, multiplier: int = 1) -> str:
    """Scale ``"N/period"`` (e.g. ``"30/minute"``) by integer factors, floor 1."""
    amount, _, period = limit.partition("/")
    scaled = max(1, int(amount) * multiplier // divisor)
    return f"{scaled}/{period}"


def auth_limit() -> str:
    """Login/register/logout limit, from ``AUTH_RATE_LIMIT``."""
    return get_settings().auth_rate_limit


def refresh_limit() -> str:
    """Token refresh is called routinely by the SPA: 3x the auth limit."""
    return scale_limit(get_settings().auth_rate_limit, multiplier=3)


def valuation_limit() -> str:
    """Single valuation limit, from ``VALUATION_RATE_LIMIT``."""
    return get_settings().valuation_rate_limit


def batch_valuation_limit() -> str:
    """Batch requests score up to 50 cars each: a third of the single limit."""
    return scale_limit(get_settings().valuation_rate_limit, divisor=3)


limiter = Limiter(key_func=_client_key, headers_enabled=True)
