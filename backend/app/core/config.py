"""Application settings loaded from environment variables."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Annotated

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """CarValuate backend configuration.

    Fails fast at startup when required variables are missing.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    secret_key: str = Field(..., min_length=16)
    database_url: str = "sqlite:///./carvaluate.local.db"
    access_token_expire_minutes: int = 15
    refresh_token_expire_days: int = 7
    jwt_issuer: str = "carvaluate"
    jwt_algorithm: str = "HS256"
    cors_origins: Annotated[list[str], NoDecode] = Field(default=["http://localhost:5173"])
    ml_model_path: str = str((BACKEND_DIR.parent / "ml" / "models" / "latest.joblib").resolve())
    env: str = "local"
    log_level: str = "INFO"
    valuation_rate_limit: str = "30/minute"
    auth_rate_limit: str = "10/minute"
    trusted_proxy_hosts: Annotated[list[str], NoDecode] = Field(default=[])

    @field_validator("cors_origins", "trusted_proxy_hosts", mode="before")
    @classmethod
    def split_origins(cls, v: str | list[str]) -> list[str]:
        if isinstance(v, str):
            return [origin.strip() for origin in v.split(",") if origin.strip()]
        return v

    @property
    def is_production(self) -> bool:
        return self.env.lower() == "production"


@lru_cache
def get_settings() -> Settings:
    """Return cached settings instance."""
    return Settings()
