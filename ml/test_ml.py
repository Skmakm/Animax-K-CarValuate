"""Contract tests for the CarValuate ML pipeline.

Run from ml/: uv run --project ../backend -m pytest test_ml.py -v
"""

from __future__ import annotations

import joblib
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

import train
from schema import (
    MODEL_INPUT_FEATURES,
    REQUIRED_COLUMNS,
    DataValidationError,
    validate_dataframe,
)

SMOKE_ROWS = 800
SMOKE_SAMPLE_SEED = 7
SMOKE_TRAIN_SEED = 42


@pytest.fixture(scope="module")
def smoke_artifact(tmp_path_factory):
    """Train once on a small subset and load the exported artifact."""
    df = train.load_and_validate(train.DEFAULT_DATA_PATH)
    subset = df.sample(n=SMOKE_ROWS, random_state=SMOKE_SAMPLE_SEED)
    trained = train.train_models(subset, seed=SMOKE_TRAIN_SEED)
    metrics = train.evaluate(trained["pipeline"], trained["X_test"], trained["y_test"])
    output_dir = tmp_path_factory.mktemp("smoke")
    train.export_artifact(
        trained,
        metrics,
        seed=SMOKE_TRAIN_SEED,
        artifact_path=output_dir / "latest.joblib",
        metrics_path=output_dir / "metrics.json",
        metadata_path=output_dir / "metadata.json",
    )
    artifact = joblib.load(output_dir / "latest.joblib")
    return {"artifact": artifact, "artifact_path": output_dir / "latest.joblib", "subset": subset}


class TestValidateDataframe:
    def test_passes_on_real_csv(self) -> None:
        df = pd.read_csv(train.DEFAULT_DATA_PATH)
        assert validate_dataframe(df) is None

    def test_fails_on_missing_column(self) -> None:
        df = pd.read_csv(train.DEFAULT_DATA_PATH).drop(columns=["price"])
        with pytest.raises(DataValidationError, match="price"):
            validate_dataframe(df)

    def test_fails_on_bad_year(self) -> None:
        df = pd.read_csv(train.DEFAULT_DATA_PATH).copy()
        df.loc[0, "year"] = 1899
        with pytest.raises(DataValidationError, match="year"):
            validate_dataframe(df)

    def test_fails_on_negative_mileage(self) -> None:
        df = pd.read_csv(train.DEFAULT_DATA_PATH).copy()
        df.loc[0, "mileage"] = -5
        with pytest.raises(DataValidationError, match="mileage"):
            validate_dataframe(df)

    def test_fails_on_bad_categorical(self) -> None:
        df = pd.read_csv(train.DEFAULT_DATA_PATH).copy()
        df.loc[0, "fuel_type"] = "Rocket"
        with pytest.raises(DataValidationError, match="fuel_type"):
            validate_dataframe(df)

    def test_fails_on_bad_owner_count(self) -> None:
        df = pd.read_csv(train.DEFAULT_DATA_PATH).copy()
        df.loc[0, "owner_count"] = 7
        with pytest.raises(DataValidationError, match="owner_count"):
            validate_dataframe(df)

    def test_fails_on_nonpositive_price(self) -> None:
        df = pd.read_csv(train.DEFAULT_DATA_PATH).copy()
        df.loc[0, "price"] = 0
        with pytest.raises(DataValidationError, match="price"):
            validate_dataframe(df)


class TestTrainSmoke:
    def test_artifact_created_and_loadable(self, smoke_artifact) -> None:
        assert smoke_artifact["artifact_path"].exists()

    def test_artifact_keys(self, smoke_artifact) -> None:
        assert set(smoke_artifact["artifact"].keys()) == set(train.EXPECTED_ARTIFACT_KEYS)

    def test_feature_columns_match_contract(self, smoke_artifact) -> None:
        assert smoke_artifact["artifact"]["feature_columns"] == MODEL_INPUT_FEATURES

    def test_pipelines_are_fitted(self, smoke_artifact) -> None:
        for key in ["pipeline", "pipeline_q10", "pipeline_q90"]:
            assert isinstance(smoke_artifact["artifact"][key], Pipeline)

    def test_metadata_contents(self, smoke_artifact) -> None:
        metadata = smoke_artifact["artifact"]["metadata"]
        for key in ["version", "trained_at", "seed", "sklearn", "xgboost", "feature_columns", "metrics"]:
            assert key in metadata
        assert set(metadata["metrics"]) == {"mae", "rmse", "mape", "r2"}


class TestInferenceSanity:
    def _batch(self, smoke_artifact: dict, n: int = 120) -> pd.DataFrame:
        return smoke_artifact["subset"].sample(n=n, random_state=99)[MODEL_INPUT_FEATURES]

    def test_predictions_positive(self, smoke_artifact) -> None:
        X = self._batch(smoke_artifact)
        for key in ["pipeline", "pipeline_q10", "pipeline_q90"]:
            assert (smoke_artifact["artifact"][key].predict(X) > 0).all()

    def test_quantile_ordering(self, smoke_artifact) -> None:
        X = self._batch(smoke_artifact)
        q10 = smoke_artifact["artifact"]["pipeline_q10"].predict(X)
        point = smoke_artifact["artifact"]["pipeline"].predict(X)
        q90 = smoke_artifact["artifact"]["pipeline_q90"].predict(X)
        assert (q10 <= point).all()
        assert (point <= q90).all()

    def test_identical_inputs_identical_output(self, smoke_artifact) -> None:
        X = self._batch(smoke_artifact, n=30)
        first = smoke_artifact["artifact"]["pipeline"].predict(X)
        second = smoke_artifact["artifact"]["pipeline"].predict(X.copy())
        assert (first == second).all()

    def test_newer_year_higher_price(self, smoke_artifact) -> None:
        X = self._batch(smoke_artifact)
        newer = X.copy()
        newer["year"] = newer["year"] + 1
        predictions = smoke_artifact["artifact"]["pipeline"].predict(X)
        predictions_newer = smoke_artifact["artifact"]["pipeline"].predict(newer)
        assert (predictions_newer >= predictions).all()

    def test_lower_mileage_higher_price(self, smoke_artifact) -> None:
        X = self._batch(smoke_artifact)
        lower = X.copy()
        lower["mileage"] = (lower["mileage"] * 0.5).astype(int)
        predictions = smoke_artifact["artifact"]["pipeline"].predict(X)
        predictions_lower = smoke_artifact["artifact"]["pipeline"].predict(lower)
        assert (predictions_lower >= predictions).all()


class TestDeterminism:
    def test_same_seed_identical_holdout_metrics(self) -> None:
        df = train.load_and_validate(train.DEFAULT_DATA_PATH)
        subset = df.sample(n=SMOKE_ROWS, random_state=SMOKE_SAMPLE_SEED)
        first = train.train_models(subset, seed=SMOKE_TRAIN_SEED)
        second = train.train_models(subset, seed=SMOKE_TRAIN_SEED)
        metrics_first = train.evaluate(first["pipeline"], first["X_test"], first["y_test"])
        metrics_second = train.evaluate(second["pipeline"], second["X_test"], second["y_test"])
        assert metrics_first == metrics_second


class TestReferenceSampleHygiene:
    """The exported attribution background must come from the training split only."""

    def _trained_and_exported(self, tmp_path):
        df = train.load_and_validate(train.DEFAULT_DATA_PATH)
        subset = df.sample(n=SMOKE_ROWS, random_state=SMOKE_SAMPLE_SEED)
        trained = train.train_models(subset, seed=SMOKE_TRAIN_SEED)
        metrics = train.evaluate(trained["pipeline"], trained["X_test"], trained["y_test"])
        output_dir = tmp_path / "hygiene"
        output_dir.mkdir()
        train.export_artifact(
            trained,
            metrics,
            seed=SMOKE_TRAIN_SEED,
            artifact_path=output_dir / "latest.joblib",
            metrics_path=output_dir / "metrics.json",
            metadata_path=output_dir / "metadata.json",
        )
        artifact = joblib.load(output_dir / "latest.joblib")
        return trained, artifact

    def test_reference_sample_rows_are_training_rows_only(self, tmp_path) -> None:
        trained, artifact = self._trained_and_exported(tmp_path)
        columns = artifact["feature_columns"]
        train_rows = {tuple(row[col] for col in columns) for row in trained["X_train"].to_dict("records")}
        test_rows = {tuple(row[col] for col in columns) for row in trained["X_test"].to_dict("records")}
        reference_rows = {
            tuple(row[col] for col in columns) for row in artifact["reference_sample"]
        }
        assert reference_rows, "reference_sample must not be empty"
        assert reference_rows <= train_rows
        assert reference_rows.isdisjoint(test_rows)

    def test_reference_sample_size_capped(self, tmp_path) -> None:
        trained, artifact = self._trained_and_exported(tmp_path)
        assert len(artifact["reference_sample"]) == min(
            train.REFERENCE_SAMPLE_SIZE, len(trained["X_train"])
        )
