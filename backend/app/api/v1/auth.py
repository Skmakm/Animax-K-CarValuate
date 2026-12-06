"""Authentication endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request, Response, status
from sqlalchemy.orm import Session

from app.api.deps import get_current_user, get_request_settings
from app.core.config import Settings
from app.core.rate_limit import auth_limit, limiter, refresh_limit
from app.db.models import User
from app.db.session import get_db
from app.schemas.auth import LoginIn, RefreshIn, RegisterIn, TokenPair, UserPublic
from app.services import auth_service

router = APIRouter(prefix="/auth", tags=["auth"])


@router.post(
    "/register",
    response_model=UserPublic,
    status_code=status.HTTP_201_CREATED,
    summary="Register a new account",
)
@limiter.limit(auth_limit)
def register(
    payload: RegisterIn,
    request: Request,
    response: Response,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_request_settings),
) -> User:
    """Create an account with a bcrypt-hashed password."""
    return auth_service.register_user(db, payload, settings)


@router.post("/login", response_model=TokenPair, summary="Log in")
@limiter.limit(auth_limit)
def login(
    payload: LoginIn,
    request: Request,
    response: Response,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_request_settings),
) -> TokenPair:
    """Verify credentials and issue access + rotating refresh tokens."""
    user = auth_service.authenticate(db, payload.email, payload.password, settings)
    access, refresh, expires_in = auth_service.issue_tokens(user, settings, db)
    return TokenPair(access_token=access, refresh_token=refresh, expires_in=expires_in)


@router.post("/refresh", response_model=TokenPair, summary="Refresh tokens")
@limiter.limit(refresh_limit)
def refresh(
    payload: RefreshIn,
    request: Request,
    response: Response,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_request_settings),
) -> TokenPair:
    """Exchange a valid refresh token for new tokens (rotation + replay detection)."""
    _user, access, new_refresh, expires_in = auth_service.rotate_refresh_token(
        db, payload.refresh_token, settings
    )
    return TokenPair(access_token=access, refresh_token=new_refresh, expires_in=expires_in)


@router.post("/logout", status_code=status.HTTP_204_NO_CONTENT, summary="Log out")
@limiter.limit(auth_limit)
def logout(
    request: Request,
    response: Response,
    current: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> None:
    """Revoke every active refresh token for the authenticated user."""
    auth_service.revoke_all_for_user(db, current.id)


@router.get("/me", response_model=UserPublic, summary="Current user")
def me(current: User = Depends(get_current_user)) -> User:
    """Return the authenticated user's profile."""
    return current
