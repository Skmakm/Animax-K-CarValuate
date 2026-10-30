"""Train the CarValuate used-car price models and export the serving artifact.

Usage:
    uv run --project ../backend python train.py [--data ml/data/cars.csv] [--seed 42] [--no-gate]
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))

from app.ml_transformers import CarAgeAdder, QuantileBoundRegressor
from schema import (
    ALLOWED_CATEGORICALS,
    CATEGORICAL_FEATURES,
    DERIVED_FEATURES,
    MODEL_INPUT_FEATURES,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
    validate_dataframe,
)

ML_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_PATH = ML_DIR / "data" / "cars.csv"
MODELS_DIR = ML_DIR / "models"
ARTIFACT_PATH = MODELS_DIR / "latest.joblib"
METADATA_PATH = MODELS_DIR / "metadata.json"
METRICS_PATH = ML_DIR / "metrics.json"

GATE_MIN_R2 = 0.80
GATE_MAX_MAPE = 0.12
TEST_SIZE = 0.2

XGB_PARAMS: dict = {
    "n_estimators": 600,
    "learning_rate": 0.06,
    "max_depth": 5,
    "min_child_weight": 10,
    "subsample": 0.9,
    "colsample_bytree": 0.9,
    "reg_lambda": 1.0,
    "tree_method": "hist",
    "n_jobs": 4,
}

NUMERIC_OUTPUT_CONSTRAINTS = {
    "mileage": -1,
    "engine_capacity": 0,
    "owner_count": -1,
    "car_age": -1,
}

EXPECTED_ARTIFACT_KEYS = [
    "pipeline",
    "pipeline_q10",
    "pipeline_q90",
    "feature_columns",
    "metadata",
    "reference_sample",
]

REFERENCE_SAMPLE_SIZE = 64


def load_and_validate(data_path: str | Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Load the dataset CSV and validate it against the schema contract."""
    df = pd.read_csv(data_path)
    validate_dataframe(df)
    return df


def build_pipeline(seed: int = 42, quantile_alpha: float | None = None) -> Pipeline:
    """Build the full preprocessing + XGBoost pipeline (unfitted).

    All preprocessing lives inside this pipeline so the exact same object is
    reusable at inference time. Monotone constraints guarantee that newer
    cars and lower mileage never reduce the predicted price.
    """
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(
                    categories=[sorted(ALLOWED_CATEGORICALS[column]) for column in CATEGORICAL_FEATURES],
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
                CATEGORICAL_FEATURES,
            ),
            ("numeric", CarAgeAdder(), NUMERIC_FEATURES),
        ],
        remainder="drop",
    )
    params = {**XGB_PARAMS, "monotone_constraints": _monotone_constraints()}
    if quantile_alpha is None:
        regressor = XGBRegressor(objective="reg:squarederror", random_state=seed, **params)
    else:
        regressor = XGBRegressor(
            objective="reg:quantileerror",
            quantile_alpha=quantile_alpha,
            random_state=seed,
            **params,
        )
    log_target = TransformedTargetRegressor(
        regressor=regressor, func=np.log1p, inverse_func=np.expm1
    )
    return Pipeline([("preprocessor", preprocessor), ("regressor", log_target)])


def _monotone_constraints() -> tuple[int, ...]:
    """Build the per-column monotone constraint vector for XGBoost input."""
    categorical_width = sum(len(ALLOWED_CATEGORICALS[column]) for column in CATEGORICAL_FEATURES)
    numeric_output = [column for column in NUMERIC_FEATURES if column != "year"] + DERIVED_FEATURES
    return tuple(
        [0] * categorical_width + [NUMERIC_OUTPUT_CONSTRAINTS[column] for column in numeric_output]
    )


def train_models(
    df: pd.DataFrame, seed: int = 42, test_size: float = TEST_SIZE
) -> dict:
    """Fit the point model plus the q10/q90 quantile models on a seeded split.

    The exported quantile pipelines are wrapped so that q10 <= point <= q90
    always holds at inference time. Returns a dict with the three pipelines
    and the holdout split.
    """
    X = df[MODEL_INPUT_FEATURES]
    y = df[TARGET_COLUMN]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed
    )
    pipeline = build_pipeline(seed).fit(X_train, y_train)
    pipeline_q10_raw = build_pipeline(seed, quantile_alpha=0.1).fit(X_train, y_train)
    pipeline_q90_raw = build_pipeline(seed, quantile_alpha=0.9).fit(X_train, y_train)
    return {
        "pipeline": pipeline,
        "pipeline_q10": Pipeline(
            [("regressor", QuantileBoundRegressor(pipeline, pipeline_q10_raw, bound="lower"))]
        ),
        "pipeline_q90": Pipeline(
            [("regressor", QuantileBoundRegressor(pipeline, pipeline_q90_raw, bound="upper"))]
        ),
        "X_train": X_train,
        "X_test": X_test,
        "y_test": y_test,
        "df_full": df,
    }


def evaluate(model: Pipeline, X: pd.DataFrame, y: pd.Series) -> dict:
    """Compute MAE, RMSE, MAPE and R2 for a fitted pipeline on held-out data."""
    predictions = model.predict(X)
    return {
        "mae": float(mean_absolute_error(y, predictions)),
        "rmse": float(root_mean_squared_error(y, predictions)),
        "mape": float(np.mean(np.abs((y - predictions) / y))),
        "r2": float(r2_score(y, predictions)),
    }


def export_artifact(
    trained: dict,
    metrics: dict,
    seed: int,
    artifact_path: Path = ARTIFACT_PATH,
    metrics_path: Path = METRICS_PATH,
    metadata_path: Path = METADATA_PATH,
) -> dict:
    """Export the joblib artifact plus metrics.json and models/metadata.json."""
    trained_at = datetime.now(timezone.utc)
    metadata = {
        "version": trained_at.strftime("%Y%m%dT%H%M%SZ"),
        "trained_at": trained_at.isoformat(),
        "seed": seed,
        "sklearn": sklearn.__version__,
        "xgboost": xgboost.__version__,
        "feature_columns": list(MODEL_INPUT_FEATURES),
        "metrics": metrics,
    }
    artifact = {
        "pipeline": trained["pipeline"],
        "pipeline_q10": trained["pipeline_q10"],
        "pipeline_q90": trained["pipeline_q90"],
        "feature_columns": list(MODEL_INPUT_FEATURES),
        "metadata": metadata,
        # Drawn from the TRAINING split only: no holdout rows may influence
        # anything exported with the artifact (attribution background).
        "reference_sample": trained["X_train"]
        .sample(n=min(REFERENCE_SAMPLE_SIZE, len(trained["X_train"])), random_state=seed)[
            list(MODEL_INPUT_FEATURES)
        ]
        .to_dict("records"),
    }
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, artifact_path)
    metrics_path.write_text(
        json.dumps({**metrics, "version": metadata["version"], "timestamp": metadata["trained_at"]}, indent=2)
        + "\n"
    )
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
    return metadata


def passes_quality_gate(metrics: dict) -> bool:
    """Return True when holdout metrics clear the release thresholds."""
    return metrics["r2"] >= GATE_MIN_R2 and metrics["mape"] <= GATE_MAX_MAPE


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train CarValuate price models")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-gate", action="store_true", help="Skip the quality gate (CI smoke runs)")
    args = parser.parse_args(argv)

    df = load_and_validate(args.data)
    print(f"Loaded {len(df)} rows from {args.data}")

    trained = train_models(df, seed=args.seed)
    metrics = evaluate(trained["pipeline"], trained["X_test"], trained["y_test"])
    print(
        "Holdout metrics: "
        + ", ".join(f"{name}={value:.4f}" for name, value in metrics.items())
    )

    if not passes_quality_gate(metrics):
        print(
            f"Quality gate FAILED: required R2 >= {GATE_MIN_R2} and MAPE <= {GATE_MAX_MAPE}; "
            "no artifact written"
        )
        if not args.no_gate:
            sys.exit(1)
        print("Continuing because --no-gate was set")

    metadata = export_artifact(trained, metrics, seed=args.seed)
    print(f"Artifact written to {ARTIFACT_PATH} (version {metadata['version']})")
    print(f"Metrics written to {METRICS_PATH}")


if __name__ == "__main__":
    main()
