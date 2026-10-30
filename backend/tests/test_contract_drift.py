"""Contract-drift tests: ml/schema.py MUST stay aligned with backend validation.

The ML dataset contract (`ml/schema.py`), the API input schema (`CarInput`),
and the serving transformers (`app/ml_transformers.py`) duplicate the same
rules by design: `ml_transformers` must stay importable at its current module
path (the joblib artifact pickles references to it), and `ml/` is a separate
code root. These tests make silent divergence fail CI instead of relying on
review diligence.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

from app.ml_transformers import REFERENCE_YEAR as TRANSFORMERS_REFERENCE_YEAR
from app.schemas.valuation import CarInput

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "ml"))

from schema import (  # noqa: E402
    ALLOWED_CATEGORICALS,
    BODY_TYPES,
    ENGINE_CAPACITY_RANGE,
    FUEL_TYPES,
    MILEAGE_MAX,
    MODEL_INPUT_FEATURES,
    OWNER_COUNT_RANGE,
    TRANSMISSIONS,
    YEAR_RANGE,
)
from schema import REFERENCE_YEAR as ML_REFERENCE_YEAR  # noqa: E402

VALID_CAR: dict[str, object] = {
    "make": "Toyota",
    "model": "Corolla",
    "year": 2020,
    "mileage": 40000,
    "fuel_type": "Petrol",
    "transmission": "Automatic",
    "body_type": "Sedan",
    "engine_capacity": 1.8,
    "owner_count": 1,
}


def _car(**overrides: object) -> dict[str, object]:
    return {**VALID_CAR, **overrides}


def assert_accepted(values: dict[str, object]) -> None:
    CarInput(**_car(**values))


def assert_rejected(values: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        CarInput(**_car(**values))


class TestFeatureContract:
    def test_car_input_fields_match_model_input_features(self) -> None:
        assert set(CarInput.model_fields) == set(MODEL_INPUT_FEATURES)

    def test_reference_year_agrees_between_ml_schema_and_transformers(self) -> None:
        assert ML_REFERENCE_YEAR == TRANSFORMERS_REFERENCE_YEAR


class TestCategoricalContract:
    def test_fuel_type_sets_are_equal(self) -> None:
        assert set(FUEL_TYPES) == ALLOWED_CATEGORICALS["fuel_type"]

    def test_transmission_sets_are_equal(self) -> None:
        assert set(TRANSMISSIONS) == ALLOWED_CATEGORICALS["transmission"]

    def test_body_type_sets_are_equal(self) -> None:
        assert set(BODY_TYPES) == ALLOWED_CATEGORICALS["body_type"]

    def test_api_accepts_every_ml_categorical_value(self) -> None:
        for field, values in (
            ("fuel_type", sorted(FUEL_TYPES)),
            ("transmission", sorted(TRANSMISSIONS)),
            ("body_type", sorted(BODY_TYPES)),
        ):
            for value in values:
                assert_accepted({field: value})

    def test_api_rejects_values_outside_ml_categorical_sets(self) -> None:
        invalid_values = {"fuel_type": "Rocket", "transmission": "CVT", "body_type": "Van"}
        for field, invalid in invalid_values.items():
            assert invalid not in ALLOWED_CATEGORICALS[field]
            assert_rejected({field: invalid})


class TestNumericBoundsContract:
    def test_year_bounds_come_from_ml_contract(self) -> None:
        low, high = YEAR_RANGE
        assert_accepted({"year": low})
        assert_accepted({"year": high})
        assert_rejected({"year": low - 1})
        assert_rejected({"year": high + 1})

    def test_mileage_bounds_come_from_ml_contract(self) -> None:
        assert_accepted({"mileage": 0})
        assert_accepted({"mileage": MILEAGE_MAX})
        assert_rejected({"mileage": -1})
        assert_rejected({"mileage": MILEAGE_MAX + 1})

    def test_engine_capacity_bounds_come_from_ml_contract(self) -> None:
        low, high = ENGINE_CAPACITY_RANGE
        assert_accepted({"engine_capacity": low})
        assert_accepted({"engine_capacity": high})
        assert_rejected({"engine_capacity": low - 0.1})
        assert_rejected({"engine_capacity": high + 0.1})

    def test_owner_count_bounds_come_from_ml_contract(self) -> None:
        low, high = OWNER_COUNT_RANGE
        assert_accepted({"owner_count": low})
        assert_accepted({"owner_count": high})
        assert_rejected({"owner_count": low - 1})
        assert_rejected({"owner_count": high + 1})
