## ADDED Requirements

### Requirement: Dataset ingestion and validation
The ML pipeline SHALL ingest a used-car dataset (CSV) and validate its schema (required columns, types, value ranges) before training, failing with a clear error on contract violation.

#### Scenario: Valid dataset passes validation
- **WHEN** `train.py` runs against a CSV containing all required columns (make, model, year, mileage, fuel_type, transmission, owner_count, engine_capacity, price, etc.) with valid types
- **THEN** validation passes and preprocessing begins

#### Scenario: Invalid dataset fails fast
- **WHEN** the CSV is missing a required column or contains out-of-range values (e.g., year < 1950, mileage < 0)
- **THEN** training aborts with a non-zero exit code and an error message naming the violated constraint

### Requirement: Reproducible training pipeline
The pipeline SHALL clean data, engineer features, split train/holdout deterministically (fixed seed), and train an XGBoost model via a scikit-learn Pipeline that encapsulates all preprocessing.

#### Scenario: Deterministic retraining
- **WHEN** the training script is run twice with the same seed and dataset
- **THEN** holdout metrics match within floating-point tolerance

### Requirement: Model evaluation and quality gate
The pipeline SHALL evaluate the trained model on a holdout set reporting MAE, RMSE, MAPE, and R², and SHALL fail the training run if R² < 0.80 or MAPE > 12%.

#### Scenario: Quality gate passes
- **WHEN** the holdout metrics satisfy R² ≥ 0.80 and MAPE ≤ 12%
- **THEN** metrics are written to `ml/metrics.json` and the artifact is exported

#### Scenario: Quality gate fails
- **WHEN** holdout R² < 0.80 or MAPE > 12%
- **THEN** training exits non-zero and no new model artifact is promoted

### Requirement: Versioned model artifact export
The pipeline SHALL export a `joblib`-serialized pipeline plus a `metadata.json` (feature list, metrics, versions, timestamp) into `ml/models/`, with `latest.joblib` pointing at the newest passing model.

#### Scenario: Artifact export
- **WHEN** training succeeds
- **THEN** `ml/models/latest.joblib` and its sidecar metadata exist and can be deserialized by the inference module

### Requirement: Confidence range and attributions
The pipeline SHALL train auxiliary quantile models (q10/q90) for a confidence range and expose permutation importance for per-request feature attributions.

#### Scenario: Confidence band sanity
- **WHEN** predictions are produced on holdout data
- **THEN** q10 prediction ≤ point prediction ≤ q90 prediction for every sample
