"""Auth request/response schemas."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict, EmailStr, Field


class RegisterIn(BaseModel):
    """Registration payload."""

    name: str = Field(min_length=1, max_length=120)
    email: EmailStr
    password: str = Field(min_length=8, max_length=128)


class LoginIn(BaseModel):
    """Login payload."""

    email: EmailStr
    password: str = Field(min_length=1, max_length=128)


class RefreshIn(BaseModel):
    """Refresh token exchange payload."""

    refresh_token: str = Field(min_length=10, max_length=256)


class UserPublic(BaseModel):
    """User representation without credentials."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    name: str
    email: EmailStr
    created_at: datetime


class TokenPair(BaseModel):
    """Issued tokens with expiry metadata."""

    access_token: str
    refresh_token: str
    token_type: str = "bearer"
    expires_in: int
