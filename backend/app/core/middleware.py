"""Request-ID propagation and structured request logging middleware."""

from __future__ import annotations

import time
import uuid

import structlog
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import Response

from app.core.rate_limit import client_address

REQUEST_ID_HEADER = "X-Request-ID"

logger = structlog.get_logger("app.request")


class RequestContextMiddleware(BaseHTTPMiddleware):
    """Propagate X-Request-ID (or generate one) and log each request."""

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        request_id = request.headers.get(REQUEST_ID_HEADER) or uuid.uuid4().hex[:12]
        structlog.contextvars.bind_contextvars(request_id=request_id)

        start = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            duration_ms = round((time.perf_counter() - start) * 1000, 2)
            logger.exception(
                "request_failed",
                method=request.method,
                path=request.url.path,
                duration_ms=duration_ms,
            )
            structlog.contextvars.clear_contextvars()
            raise

        duration_ms = round((time.perf_counter() - start) * 1000, 2)
        response.headers[REQUEST_ID_HEADER] = request_id
        peer = request.client.host if request.client else "unknown"
        logger.info(
            "request_completed",
            method=request.method,
            path=request.url.path,
            status=response.status_code,
            duration_ms=duration_ms,
            # The direct peer is the reverse proxy in production; logging it
            # (but never the end user's IP) shows which TRUSTED_PROXY_HOSTS to
            # configure. client_via_proxy says whether X-Forwarded-For was used.
            peer=peer,
            client_via_proxy=client_address(request) != peer,
        )
        structlog.contextvars.clear_contextvars()
        return response
