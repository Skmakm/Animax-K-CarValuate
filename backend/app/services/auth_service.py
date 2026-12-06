"""Authentication and refresh-token rotation logic."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.errors import ConflictError, UnauthorizedError
from app.core.security import (
    create_access_token,
    generate_refresh_token,
    hash_password,
    hash_refresh_token,
    refresh_token_expiry,
    verify_password,
)
from app.db.models import RefreshToken, User
from app.schemas.auth import RegisterIn


def register_user(db: Session, payload: RegisterIn, settings: Settings) -> User:
    """Create a user with a bcrypt-hashed password; 409 on duplicate email."""
    email = payload.email.lower()
    existing = db.scalar(select(User).where(User.email == email))
    if existing is not None:
        raise ConflictError("An account with this email already exists.")
    user = User(
        email=email,
        name=payload.name.strip(),
        hashed_password=hash_password(payload.password),
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    return user


def authenticate(db: Session, email: str, password: str, settings: Settings) -> User:
    """Verify credentials and return the user; generic 401 otherwise."""
    user = db.scalar(select(User).where(User.email == email.lower()))
    if user is None or not user.is_active or not verify_password(password, user.hashed_password):
        raise UnauthorizedError("Invalid email or password.")
    return user


def issue_tokens(user: User, settings: Settings, db: Session) -> tuple[str, str, int]:
    """Return (access_token, refresh_token, access_expires_in_seconds)."""
    access, _expires_at = create_access_token(user.id, settings)
    expires_in = settings.access_token_expire_minutes * 60

    plaintext, token_hash, _now = generate_refresh_token()
    db.add(
        RefreshToken(
            user_id=user.id,
            token_hash=token_hash,
            family_id=uuid.uuid4().hex,
            expires_at=refresh_token_expiry(settings),
        )
    )
    db.commit()
    return access, plaintext, expires_in


def rotate_refresh_token(
    db: Session, presented: str, settings: Settings
) -> tuple[User, str, str, int]:
    """Exchange a valid refresh token for new tokens; detect replay.

    Reuse of a revoked/used token revokes the whole family.
    """
    token_hash = hash_refresh_token(presented)
    row = db.scalar(select(RefreshToken).where(RefreshToken.token_hash == token_hash))

    if row is None:
        raise UnauthorizedError("Invalid refresh token.")

    now = datetime.now(UTC)
    if row.revoked_at is not None:
        _revoke_family(db, row.family_id)
        raise UnauthorizedError("Refresh token has been revoked.")
    if row.expires_at.replace(tzinfo=UTC) <= now:
        raise UnauthorizedError("Refresh token has expired.")

    row.revoked_at = now
    user = db.scalar(select(User).where(User.id == row.user_id))
    if user is None or not user.is_active:
        raise UnauthorizedError("User account is inactive.")

    access, _ = create_access_token(user.id, settings)
    expires_in = settings.access_token_expire_minutes * 60
    plaintext, new_hash, _ = generate_refresh_token()
    db.add(
        RefreshToken(
            user_id=user.id,
            token_hash=new_hash,
            family_id=row.family_id,
            expires_at=refresh_token_expiry(settings),
        )
    )
    db.commit()
    return user, access, plaintext, expires_in


def revoke_all_for_user(db: Session, user_id: int) -> int:
    """Revoke every active refresh token the user owns; return the count."""
    rows = db.scalars(
        select(RefreshToken).where(
            RefreshToken.user_id == user_id, RefreshToken.revoked_at.is_(None)
        )
    ).all()
    now = datetime.now(UTC)
    for row in rows:
        row.revoked_at = now
    db.commit()
    return len(rows)


def _revoke_family(db: Session, family_id: str) -> None:
    rows = db.scalars(
        select(RefreshToken).where(
            RefreshToken.family_id == family_id, RefreshToken.revoked_at.is_(None)
        )
    ).all()
    now = datetime.now(UTC)
    for row in rows:
        row.revoked_at = now
    db.commit()
