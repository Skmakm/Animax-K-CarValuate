"""Quote persistence schemas."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict

from app.schemas.valuation import Attribution


class QuoteOut(BaseModel):
    """A stored valuation quote."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    make: str
    model: str
    year: int
    mileage: int
    fuel_type: str
    transmission: str
    body_type: str
    engine_capacity: float
    owner_count: int
    predicted_price: float
    price_low: float
    price_high: float
    currency: str
    model_version: str
    created_at: datetime


class QuotePage(BaseModel):
    """Paginated quote history."""

    items: list[QuoteOut]
    total: int
    limit: int
    offset: int


__all__ = ["Attribution", "QuoteOut", "QuotePage"]
