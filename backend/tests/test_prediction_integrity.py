"""Finite-prediction guarantee: non-finite model outputs never reach clients."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.schemas.valuation import CarInput
from app.services import model_runtime
from app.services.valuation_service import PredictionIntegrityError, predict_batch

EDGE_CARS = [
    {"year": 2000, "mileage": 400_000},  # oldest + max mileage
    {"year": 2026, "mileage": 0},  # newest allowed year (car_age = 0)
    {"year": 2000, "mileage": 0},  # combined extremes
    {"engine_capacity": 1.0},  # smallest allowed engine
    {"engine_capacity": 5.0},  # largest allowed engine
]


def _payload(**overrides: Any) -> dict[str, Any]:
    car = {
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
    car.update(overrides)
    return {"car": car, "save": False}


class _FakePipeline:
    def __init__(self, values: np.ndarray) -> None:
        self._values = values

    def predict(self, df: Any) -> np.ndarray:
        return self._values[: len(df)]


def _fake_artifact(values: np.ndarray) -> dict[str, Any]:
    return {
        "pipeline": _FakePipeline(values),
        "pipeline_q10": _FakePipeline(values),
        "pipeline_q90": _FakePipeline(values),
        "feature_columns": [
            "make",
            "model",
            "fuel_type",
            "transmission",
            "body_type",
            "year",
            "mileage",
            "engine_capacity",
            "owner_count",
        ],
        "metadata": {"version": "test"},
        "reference_sample": [],
    }


class TestNonFiniteGuard:
    def test_nan_prediction_raises_integrity_error(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(model_runtime, "_artifact", _fake_artifact(np.array([np.nan])))
        car = CarInput(
            make="Toyota",
            model="Corolla",
            year=2020,
            mileage=40000,
            fuel_type="Petrol",
            transmission="Automatic",
            body_type="Sedan",
            engine_capacity=1.8,
            owner_count=1,
        )
        with pytest.raises(PredictionIntegrityError) as exc_info:
            predict_batch([car])
        assert exc_info.value.status_code == 500

    def test_infinite_prediction_raises_integrity_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(model_runtime, "_artifact", _fake_artifact(np.array([np.inf])))
        car = CarInput(
            make="Honda",
            model="Civic",
            year=2019,
            mileage=50000,
            fuel_type="Diesel",
            transmission="Manual",
            body_type="Hatchback",
            engine_capacity=1.6,
            owner_count=2,
        )
        with pytest.raises(PredictionIntegrityError):
            predict_batch([car])

    def test_api_returns_problem_details_not_nan_json(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(model_runtime, "_artifact", _fake_artifact(np.array([np.nan])))
        response = client.post("/api/v1/valuations", json=_payload())
        assert response.status_code == 500
        body = response.json()
        assert body["title"] == "Prediction Error"
        assert "NaN" not in response.text


class TestEdgeRangePredictions:
    @pytest.mark.parametrize("overrides", EDGE_CARS)
    def test_extremes_produce_finite_ordered_prices(
        self, client: TestClient, overrides: dict[str, int]
    ) -> None:
        response = client.post("/api/v1/valuations", json=_payload(**overrides))
        assert response.status_code == 200
        valuation = response.json()["valuation"]
        price, low, high = valuation["price"], valuation["price_low"], valuation["price_high"]
        assert all(math.isfinite(v) for v in (price, low, high))
        assert 0 < low <= price <= high
