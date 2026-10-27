"""Custom sklearn transformers embedded in the trained joblib artifact.

These classes MUST live in an importable backend module: the artifact pickles
references to them, and the API process unpickles it at startup. Keep them
module-level and closure-free so joblib can serialize them. Any change to
class/module paths invalidates previously trained artifacts.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin

DERIVED_FEATURES = ["car_age"]
REFERENCE_YEAR = 2026


class CarAgeAdder(BaseEstimator, TransformerMixin):
    """Replace the ``year`` column with a derived ``car_age`` column.

    ``car_age`` is computed as ``reference_year - year`` so the model sees a
    feature that increases monotonically with vehicle age.
    """

    def __init__(self, reference_year: int = REFERENCE_YEAR) -> None:
        self.reference_year = reference_year

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> CarAgeAdder:
        if isinstance(X, pd.DataFrame):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        result = X.copy()
        result["car_age"] = self.reference_year - result["year"].astype(int)
        return result.drop(columns=["year"])

    def get_feature_names_out(self, input_features: list[str] | None = None) -> list[str]:
        if input_features is None:
            if not hasattr(self, "feature_names_in_"):
                raise ValueError("input_features is required before CarAgeAdder is fitted")
            input_features = list(self.feature_names_in_)
        return [column for column in input_features if column != "year"] + DERIVED_FEATURES


class QuantileBoundRegressor(BaseEstimator, RegressorMixin):
    """Prevent quantile crossing by clamping against the point prediction.

    Wraps two fully fitted pipelines (both taking raw input features) and
    returns ``min(quantile, point)`` for ``bound="lower"`` or
    ``max(quantile, point)`` for ``bound="upper"``.
    """

    def __init__(
        self,
        point_pipeline: object,
        quantile_pipeline: object,
        bound: str = "lower",
    ) -> None:
        self.point_pipeline = point_pipeline
        self.quantile_pipeline = quantile_pipeline
        self.bound = bound

    def fit(self, X: object, y: object = None) -> QuantileBoundRegressor:
        return self

    def __sklearn_is_fitted__(self) -> bool:
        return True

    def predict(self, X: object) -> np.ndarray:
        quantile = np.asarray(self.quantile_pipeline.predict(X))  # type: ignore[attr-defined]
        point = np.asarray(self.point_pipeline.predict(X))  # type: ignore[attr-defined]
        if self.bound == "lower":
            return np.minimum(quantile, point)  # type: ignore[no-any-return]
        return np.maximum(quantile, point)  # type: ignore[no-any-return]
