"""Application errors and RFC 7807-style problem-details responses."""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from slowapi.errors import RateLimitExceeded
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.core.logging import get_logger

logger = get_logger(__name__)

ProblemDetails = dict[str, Any]


def problem(
    status_code: int,
    title: str,
    detail: str,
    *,
    type_uri: str = "about:blank",
    errors: list[dict[str, Any]] | None = None,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    """Build a consistent problem-details JSON response."""
    body: ProblemDetails = {
        "type": type_uri,
        "title": title,
        "status": status_code,
        "detail": detail,
    }
    if errors:
        body["errors"] = errors
    return JSONResponse(status_code=status_code, content=body, headers=headers)


class AppError(Exception):
    """Base class for expected application errors."""

    status_code = status.HTTP_400_BAD_REQUEST
    title = "Application error"

    def __init__(self, detail: str, *, errors: list[dict[str, Any]] | None = None) -> None:
        super().__init__(detail)
        self.detail = detail
        self.errors = errors


class ConflictError(AppError):
    status_code = status.HTTP_409_CONFLICT
    title = "Conflict"


class UnauthorizedError(AppError):
    status_code = status.HTTP_401_UNAUTHORIZED
    title = "Unauthorized"


class NotFoundError(AppError):
    status_code = status.HTTP_404_NOT_FOUND
    title = "Not Found"


def register_error_handlers(app: FastAPI) -> None:
    """Attach uniform problem-details handlers to the app."""

    @app.exception_handler(AppError)
    async def app_error_handler(_: Request, exc: AppError) -> JSONResponse:
        headers = None
        if isinstance(exc, UnauthorizedError):
            headers = {"WWW-Authenticate": "Bearer"}
        return problem(exc.status_code, exc.title, exc.detail, errors=exc.errors, headers=headers)

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(_: Request, exc: RequestValidationError) -> JSONResponse:
        errors = [
            {
                "field": ".".join(str(part) for part in err.get("loc", [])[1:]) or "body",
                "message": err.get("msg", "Invalid value"),
                "type": err.get("type", "value_error"),
            }
            for err in exc.errors()
        ]
        return problem(
            status.HTTP_422_UNPROCESSABLE_ENTITY,
            "Validation error",
            "One or more fields failed validation.",
            errors=errors,
        )

    @app.exception_handler(StarletteHTTPException)
    async def http_exception_handler(_: Request, exc: StarletteHTTPException) -> JSONResponse:
        titles = {
            status.HTTP_401_UNAUTHORIZED: "Unauthorized",
            status.HTTP_404_NOT_FOUND: "Not Found",
            status.HTTP_405_METHOD_NOT_ALLOWED: "Method Not Allowed",
            status.HTTP_413_REQUEST_ENTITY_TOO_LARGE: "Payload Too Large",
        }
        title = titles.get(exc.status_code, "HTTP error")
        headers = dict(exc.headers) if exc.headers else None
        return problem(exc.status_code, title, str(exc.detail), headers=headers)

    @app.exception_handler(RateLimitExceeded)
    async def rate_limit_handler(_: Request, exc: RateLimitExceeded) -> JSONResponse:
        retry_after = 60
        limit = getattr(exc, "limit", None)
        item = getattr(limit, "item", None)
        if item is not None and hasattr(item, "get_expiry"):
            retry_after = max(1, int(item.get_expiry()))
        headers = {"Retry-After": str(retry_after)}
        return problem(
            status.HTTP_429_TOO_MANY_REQUESTS,
            "Too Many Requests",
            "Rate limit exceeded. Slow down and retry later.",
            headers=headers,
        )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.exception(
            "unhandled_exception",
            path=request.url.path,
            method=request.method,
            error=repr(exc),
        )
        return problem(
            status.HTTP_500_INTERNAL_SERVER_ERROR,
            "Internal Server Error",
            "An unexpected error occurred.",
        )
