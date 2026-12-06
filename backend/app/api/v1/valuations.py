"""Valuation endpoints: predict, batch predict, quote history."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Query, Request, Response, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from app.api.deps import get_current_user, get_request_settings
from app.core.config import Settings
from app.core.errors import NotFoundError
from app.core.rate_limit import batch_valuation_limit, limiter, valuation_limit
from app.db.models import User
from app.db.session import get_db
from app.schemas.quote import QuoteOut, QuotePage
from app.schemas.valuation import (
    BatchValuationRequest,
    BatchValuationResponse,
    SaveValuationRequest,
    ValuationResponse,
)
from app.services import quote_service, valuation_service

router = APIRouter(prefix="/valuations", tags=["valuations"])

bearer_scheme = HTTPBearer(auto_error=False)


def _optional_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_request_settings),
) -> User | None:
    """Resolve the user when a valid token is presented; None otherwise."""
    if credentials is None:
        return None
    try:
        return get_current_user(credentials=credentials, db=db, settings=settings)
    except Exception:
        return None


@router.post("", response_model=ValuationResponse, summary="Value a single car")
@limiter.limit(valuation_limit)
def value_car(
    payload: SaveValuationRequest,
    request: Request,
    response: Response,
    user: User | None = Depends(_optional_user),
    db: Session = Depends(get_db),
) -> ValuationResponse:
    """Predict price with confidence band and attributions.

    Authenticated callers may persist the quote via ``save: true``.
    """
    result = valuation_service.predict_batch([payload.car])[0]
    quote_id = None
    if payload.save and user is not None:
        quote = quote_service.save_quote(db, user, payload.car, result)
        quote_id = quote.id
    return ValuationResponse(car=payload.car, valuation=result, quote_id=quote_id)


@router.post(
    "/batch",
    response_model=BatchValuationResponse,
    status_code=status.HTTP_200_OK,
    summary="Value a batch of cars (max 50)",
)
@limiter.limit(batch_valuation_limit)
def value_cars(
    payload: BatchValuationRequest,
    request: Request,
    response: Response,
) -> BatchValuationResponse:
    """Predict prices for up to 50 cars, results in input order."""
    results = valuation_service.predict_batch(payload.cars)
    return BatchValuationResponse(results=results)


@router.get("/history", response_model=QuotePage, summary="List my saved quotes")
def history(
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    limit: Annotated[int, Query(ge=1, le=100)] = 10,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> QuotePage:
    """Return the authenticated user's quotes, newest first."""
    items, total = quote_service.list_quotes(db, user=user, limit=limit, offset=offset)
    return QuotePage(
        items=[QuoteOut.model_validate(item) for item in items],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get("/{quote_id}", response_model=QuoteOut, summary="Get one of my quotes")
def get_quote_by_id(
    quote_id: int,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> QuoteOut:
    """Return a quote if it belongs to the requesting user; 404 otherwise."""
    quote = quote_service.get_quote(db, user=user, quote_id=quote_id)
    if quote is None:
        raise NotFoundError("Quote not found.")
    return QuoteOut.model_validate(quote)
