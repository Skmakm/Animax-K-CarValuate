"""Rate limiting via slowapi (per-process storage)."""

from __future__ import annotations

from slowapi import Limiter
from slowapi.util import get_remote_address
from starlette.requests import Request


def _client_key(request: Request) -> str:
    """Key by remote address; indirection point for future user-based keys."""
    return str(get_remote_address(request))


limiter = Limiter(key_func=_client_key, headers_enabled=True)
