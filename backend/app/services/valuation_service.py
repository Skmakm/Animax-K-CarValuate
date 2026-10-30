"""Valuation engine: batch predictions, confidence band, attributions."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from app.core.errors import AppError
from app.core.logging import get_logger
from app.schemas.valuation import Attribution, CarInput, ValuationResult
from app.services.model_runtime import get_artifact

ATTRIBUTION_TOP_K = 5

logger = get_logger(__name__)


class PredictionIntegrityError(AppError):
    """A model output was non-finite; surfaced as a problem-details 500."""

    status_code = 500
    title = "Prediction Error"


def predict_batch(cars: list[CarInput]) -> list[ValuationResult]:
    """Score a batch of cars; returns one result per car in order."""
    artifact = get_artifact()
    columns = list(artifact["feature_columns"])
    df = pd.DataFrame([car.model_dump() for car in cars])[columns]

    point = artifact["pipeline"].predict(df)
    low = artifact["pipeline_q10"].predict(df)
    high = artifact["pipeline_q90"].predict(df)

    low = np.minimum(np.minimum(low, point), high)
    high = np.maximum(np.maximum(high, point), low)
    point = np.maximum(point, 0.0)
    low = np.maximum(low, 0.0)
    high = np.maximum(high, point)

    if not (np.isfinite(point).all() and np.isfinite(low).all() and np.isfinite(high).all()):
        logger.error("non_finite_prediction", batch_size=len(cars))
        raise PredictionIntegrityError("Valuation produced an invalid result.")

    version = str(artifact["metadata"].get("version", "unknown"))
    results: list[ValuationResult] = []
    for i, _car in enumerate(cars):
        results.append(
            ValuationResult(
                price=round(float(point[i]), 2),
                price_low=round(float(low[i]), 2),
                price_high=round(float(high[i]), 2),
                currency="USD",
                model_version=version,
                attributions=_attributions(artifact, df.iloc[i], float(point[i])),
            )
        )
    return results


def _attributions(artifact: dict[str, Any], row: pd.Series, point: float) -> list[Attribution]:
    """Per-feature marginal contribution against a background sample.

    For each feature the query row's value is substituted into the background
    rows; the mean absolute prediction shift is the feature's impact,
    normalized to percentages across all features.
    """
    columns = list(artifact["feature_columns"])
    background_raw = artifact.get("reference_sample")
    if background_raw:
        background = pd.DataFrame(background_raw)[columns]
    else:
        background = pd.DataFrame([row.to_dict()])

    base_preds = artifact["pipeline"].predict(background)
    impacts: dict[str, float] = {}
    for feature in columns:
        permuted = background.copy()
        permuted[feature] = row[feature]
        preds = artifact["pipeline"].predict(permuted)
        impacts[feature] = float(np.mean(np.abs(preds - base_preds)))

    _ = point  # impact is measured as prediction shift, not distance from point
    total = sum(impacts.values())
    if total <= 0:
        return [Attribution(feature=feature, impact=0.0) for feature in columns[:1]]

    ranked = sorted(impacts.items(), key=lambda item: item[1], reverse=True)[:ATTRIBUTION_TOP_K]
    return [
        Attribution(feature=feature, impact=round(value / total * 100.0, 2))
        for feature, value in ranked
    ]


def model_version() -> str:
    """Return the loaded model's version string."""
    try:
        return str(get_artifact()["metadata"].get("version", "unknown"))
    except RuntimeError as exc:
        raise AppError("Valuation model is unavailable.") from exc
