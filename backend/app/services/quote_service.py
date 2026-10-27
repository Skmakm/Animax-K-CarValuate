"""Quote persistence and retrieval."""

from __future__ import annotations

from fastapi import Depends
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.db.models import Quote, User
from app.db.session import get_db
from app.schemas.valuation import CarInput, ValuationResult

MAX_PAGE_LIMIT = 100


def save_quote(db: Session, user: User, car: CarInput, result: ValuationResult) -> Quote:
    """Persist a valuation as a quote owned by the user."""
    quote = Quote(
        user_id=user.id,
        make=car.make,
        model=car.model,
        year=car.year,
        mileage=car.mileage,
        fuel_type=car.fuel_type,
        transmission=car.transmission,
        body_type=car.body_type,
        engine_capacity=car.engine_capacity,
        owner_count=car.owner_count,
        predicted_price=result.price,
        price_low=result.price_low,
        price_high=result.price_high,
        currency=result.currency,
        model_version=result.model_version,
    )
    db.add(quote)
    db.commit()
    db.refresh(quote)
    return quote


def list_quotes(
    db: Session = Depends(get_db), *, user: User, limit: int, offset: int
) -> tuple[list[Quote], int]:
    """Return (quotes newest-first, total count) for the user."""
    limit = min(limit, MAX_PAGE_LIMIT)
    total = db.scalar(select(func.count()).select_from(Quote).where(Quote.user_id == user.id))
    rows = db.scalars(
        select(Quote)
        .where(Quote.user_id == user.id)
        .order_by(Quote.created_at.desc(), Quote.id.desc())
        .limit(limit)
        .offset(offset)
    ).all()
    return list(rows), int(total or 0)


def get_quote(db: Session, *, user: User, quote_id: int) -> Quote | None:
    """Fetch a quote owned by the user; None for foreign/missing quotes."""
    return db.scalar(select(Quote).where(Quote.id == quote_id, Quote.user_id == user.id))
