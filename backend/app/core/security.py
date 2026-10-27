"""Password hashing and JWT creation/verification."""

from __future__ import annotations

import hashlib
import hmac
import secrets
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any, cast

import jwt
from passlib.context import CryptContext

from app.core.config import Settings
from app.core.errors import UnauthorizedError

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto", bcrypt__rounds=12)

REFRESH_TOKEN_BYTES = 32


def hash_password(password: str) -> str:
    """Hash a plaintext password with bcrypt."""
    return cast(str, pwd_context.hash(password))


def verify_password(password: str, password_hash: str) -> bool:
    """Check a plaintext password against a bcrypt hash."""
    return cast(bool, pwd_context.verify(password, password_hash))


def create_access_token(
    user_id: int, settings: Settings, *, extra_claims: dict[str, Any] | None = None
) -> tuple[str, datetime]:
    """Return (access_token, expires_at) for the given user."""
    expires_at = datetime.now(UTC) + timedelta(minutes=settings.access_token_expire_minutes)
    claims: dict[str, Any] = {
        "sub": str(user_id),
        "iss": settings.jwt_issuer,
        "type": "access",
        "jti": uuid.uuid4().hex,
        "iat": int(datetime.now(UTC).timestamp()),
        "exp": int(expires_at.timestamp()),
    }
    if extra_claims:
        claims.update(extra_claims)
    token = jwt.encode(claims, settings.secret_key, algorithm=settings.jwt_algorithm)
    return token, expires_at


def decode_token(token: str, settings: Settings, *, expected_type: str) -> dict[str, Any]:
    """Decode and validate a JWT; raise UnauthorizedError on any failure."""
    try:
        payload = jwt.decode(
            token,
            settings.secret_key,
            algorithms=[settings.jwt_algorithm],
            issuer=settings.jwt_issuer,
        )
    except jwt.ExpiredSignatureError as exc:
        raise UnauthorizedError("Token has expired.") from exc
    except jwt.InvalidTokenError as exc:
        raise UnauthorizedError("Invalid token.") from exc

    if payload.get("type") != expected_type:
        raise UnauthorizedError("Invalid token type.")
    return payload


def generate_refresh_token() -> tuple[str, str, datetime]:
    """Return (plaintext, sha256_hash, expires_at) for a new refresh token."""
    plaintext = secrets.token_urlsafe(REFRESH_TOKEN_BYTES)
    return plaintext, hash_refresh_token(plaintext), datetime.now(UTC)


def refresh_token_expiry(settings: Settings) -> datetime:
    """Return the expiry timestamp for a new refresh token."""
    return datetime.now(UTC) + timedelta(days=settings.refresh_token_expire_days)


def hash_refresh_token(token: str) -> str:
    """Hash a refresh token for at-rest storage."""
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def constant_time_compare(a: str, b: str) -> bool:
    """Compare two strings without timing leaks."""
    return hmac.compare_digest(a.encode("utf-8"), b.encode("utf-8"))
