"""Dataset contract and feature definitions for the CarValuate ML pipeline.

This module is the single source of truth shared by dataset generation,
training, validation and the contract tests. Any change here is a breaking
contract change for the model artifact.
"""

from __future__ import annotations

import pandas as pd

TARGET_COLUMN = "price"
REFERENCE_YEAR = 2026

CATEGORICAL_FEATURES = ["make", "model", "fuel_type", "transmission", "body_type"]
NUMERIC_FEATURES = ["year", "mileage", "engine_capacity", "owner_count"]

MODEL_INPUT_FEATURES: list[str] = [
    "make",
    "model",
    "fuel_type",
    "transmission",
    "body_type",
    "year",
    "mileage",
    "engine_capacity",
    "owner_count",
]
DERIVED_FEATURES = ["car_age"]

REQUIRED_COLUMNS: list[str] = [
    "make",
    "model",
    "year",
    "mileage",
    "fuel_type",
    "transmission",
    "engine_capacity",
    "owner_count",
    "body_type",
    TARGET_COLUMN,
]

# Accepted input ranges = the ranges the model was trained on (cars.csv spans
# 2000-2025, <= 380k miles, 1.0-4.7 L). Scoring outside them would be
# extrapolation, so the API rejects it instead of returning a confident guess.
# The frontend mirrors these in frontend/src/lib/carCatalog.json (drift-tested).
YEAR_RANGE = (2000, REFERENCE_YEAR)
MILEAGE_MAX = 400_000  # miles
ENGINE_CAPACITY_RANGE = (1.0, 5.0)
OWNER_COUNT_RANGE = (1, 5)

MODEL_CATALOG: dict[str, dict[str, tuple[str, float]]] = {
    "Toyota": {"Corolla": ("Sedan", 23000.0), "Camry": ("Sedan", 29500.0), "RAV4": ("SUV", 31000.0)},
    "Honda": {"Civic": ("Sedan", 24500.0), "Accord": ("Sedan", 30500.0), "CR-V": ("SUV", 33000.0)},
    "Ford": {"Focus": ("Hatchback", 21000.0), "Fusion": ("Sedan", 25500.0), "F-150": ("Pickup", 39500.0)},
    "Volkswagen": {"Golf": ("Hatchback", 25500.0), "Passat": ("Sedan", 30000.0), "Tiguan": ("SUV", 34000.0)},
    "Hyundai": {"Accent": ("Hatchback", 16500.0), "Elantra": ("Sedan", 22000.0), "Tucson": ("SUV", 29000.0)},
    "Kia": {"Rio": ("Hatchback", 17000.0), "Forte": ("Sedan", 21000.0), "Sportage": ("SUV", 28500.0)},
    "Mazda": {"Mazda3": ("Sedan", 24000.0), "CX-5": ("SUV", 30500.0), "MX-5": ("Coupe", 29000.0)},
    "Nissan": {"Versa": ("Sedan", 16500.0), "Altima": ("Sedan", 26500.0), "Rogue": ("SUV", 30000.0)},
    "Chevrolet": {"Malibu": ("Sedan", 25000.0), "Equinox": ("SUV", 28500.0), "Silverado": ("Pickup", 41000.0)},
    "BMW": {"3 Series": ("Sedan", 44000.0), "5 Series": ("Sedan", 57000.0), "X5": ("SUV", 66000.0)},
    "Mercedes-Benz": {"C-Class": ("Sedan", 45000.0), "E-Class": ("Sedan", 58000.0), "GLC": ("SUV", 52000.0)},
    "Audi": {"A3": ("Sedan", 37000.0), "A4": ("Sedan", 42000.0), "Q5": ("SUV", 46000.0)},
}

FUEL_TYPES: frozenset[str] = frozenset({"Petrol", "Diesel", "Hybrid", "Electric"})
TRANSMISSIONS: frozenset[str] = frozenset({"Manual", "Automatic"})
BODY_TYPES: frozenset[str] = frozenset({"Sedan", "SUV", "Hatchback", "Coupe", "Pickup"})

ALLOWED_MAKES: frozenset[str] = frozenset(MODEL_CATALOG)
ALLOWED_MODELS: frozenset[str] = frozenset(
    model for models in MODEL_CATALOG.values() for model in models
)

ALLOWED_CATEGORICALS: dict[str, frozenset[str]] = {
    "make": ALLOWED_MAKES,
    "model": ALLOWED_MODELS,
    "fuel_type": FUEL_TYPES,
    "transmission": TRANSMISSIONS,
    "body_type": BODY_TYPES,
}


class DataValidationError(ValueError):
    """Raised when a DataFrame violates the CarValuate dataset contract."""


def _check_missing_columns(df: pd.DataFrame) -> None:
    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise DataValidationError(f"Missing required column: '{missing[0]}'")


def _check_no_nulls(df: pd.DataFrame, column: str) -> None:
    if df[column].isna().any():
        raise DataValidationError(f"Column '{column}' contains missing values")


def _check_categorical(df: pd.DataFrame, column: str) -> None:
    _check_no_nulls(df, column)
    allowed = ALLOWED_CATEGORICALS[column]
    invalid = ~df[column].isin(allowed)
    if invalid.any():
        value = df.loc[invalid, column].iloc[0]
        raise DataValidationError(
            f"Column '{column}' contains value '{value}' outside the allowed set {sorted(allowed)}"
        )


def _check_numeric(
    df: pd.DataFrame,
    column: str,
    low: float | None = None,
    high: float | None = None,
    integral: bool = False,
) -> None:
    _check_no_nulls(df, column)
    if not pd.api.types.is_numeric_dtype(df[column]):
        raise DataValidationError(f"Column '{column}' must be numeric, got dtype {df[column].dtype}")
    if integral and (df[column] % 1 != 0).any():
        raise DataValidationError(f"Column '{column}' must contain integer values")
    if low is not None:
        below = df[column] < low
        if below.any():
            value = df.loc[below, column].iloc[0]
            raise DataValidationError(f"Column '{column}' contains value {value} below the minimum {low}")
    if high is not None:
        above = df[column] > high
        if above.any():
            value = df.loc[above, column].iloc[0]
            raise DataValidationError(f"Column '{column}' contains value {value} above the maximum {high}")


def validate_dataframe(df: pd.DataFrame) -> None:
    """Validate a DataFrame against the dataset contract.

    Args:
        df: DataFrame expected to contain all ``REQUIRED_COLUMNS``.

    Raises:
        DataValidationError: naming the first violated constraint.
    """
    _check_missing_columns(df)
    for column in ["make", "model", "fuel_type", "transmission", "body_type"]:
        _check_categorical(df, column)
    year_low, year_high = YEAR_RANGE
    _check_numeric(df, "year", low=year_low, high=year_high, integral=True)
    _check_numeric(df, "mileage", low=0, high=MILEAGE_MAX)
    engine_low, engine_high = ENGINE_CAPACITY_RANGE
    _check_numeric(df, "engine_capacity", low=engine_low, high=engine_high)
    owner_low, owner_high = OWNER_COUNT_RANGE
    _check_numeric(df, "owner_count", low=owner_low, high=owner_high, integral=True)
    _check_numeric(df, TARGET_COLUMN, low=0, high=None)
    if not (df[TARGET_COLUMN] > 0).all():
        raise DataValidationError(f"Column '{TARGET_COLUMN}' must be strictly positive")
