"""Valuation request/response schemas.

Categorical sets and numeric ranges mirror the ML dataset contract
(`ml/schema.py`) so API validation rejects inputs the model cannot score.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

FUEL_TYPES = {"Petrol", "Diesel", "Hybrid", "Electric"}
TRANSMISSIONS = {"Manual", "Automatic"}
BODY_TYPES = {"Sedan", "SUV", "Hatchback", "Coupe", "Pickup"}

BATCH_LIMIT = 50


class CarInput(BaseModel):
    """Attributes of the car being valued."""

    make: str = Field(min_length=1, max_length=60)
    model: str = Field(min_length=1, max_length=60)
    year: int = Field(ge=2000, le=2026, description="Model year (training data range)")
    mileage: int = Field(ge=0, le=400_000, description="Odometer reading (miles)")
    fuel_type: str = Field(pattern="^(Petrol|Diesel|Hybrid|Electric)$")
    transmission: str = Field(pattern="^(Manual|Automatic)$")
    body_type: str = Field(pattern="^(Sedan|SUV|Hatchback|Coupe|Pickup)$")
    engine_capacity: float = Field(ge=1.0, le=5.0, description="Engine size (liters)")
    owner_count: int = Field(ge=1, le=5)


class Attribution(BaseModel):
    """A single feature's contribution to the prediction."""

    feature: str
    impact: float


class ValuationResult(BaseModel):
    """Prediction output for one car."""

    price: float
    price_low: float
    price_high: float
    currency: str = "USD"
    model_version: str
    attributions: list[Attribution]


class ValuationResponse(BaseModel):
    """API response for a single valuation."""

    car: CarInput
    valuation: ValuationResult
    quote_id: int | None = None


class BatchValuationRequest(BaseModel):
    """Batch valuation payload (max 50 cars)."""

    cars: list[CarInput] = Field(min_length=1, max_length=BATCH_LIMIT)


class BatchValuationResponse(BaseModel):
    """Ordered results for a batch of cars."""

    results: list[ValuationResult]


class SaveValuationRequest(BaseModel):
    """Single valuation payload; authenticated users may persist the quote."""

    car: CarInput
    save: bool = False
