## Why

The 2026-10-27 audit verified the ML prediction pipeline is architecturally sound — preprocessing lives inside a single versioned joblib artifact, evaluation is seeded and holdout-based, and API inputs are validated — but several integrity guarantees exist only by convention, not enforcement: the feature/categorical contract is hand-duplicated in three places (`ml/schema.py`, backend `CarInput`, frontend zod), `REFERENCE_YEAR` is defined twice, the shipped artifact is never checked against the current code contract, corrupt-artifact handling has no tests, a pathological NaN prediction would serialize as invalid JSON, and verified evaluation results plus limitations are not documented together. This change closes those residual gaps without touching the working application, UI, or trained model.

## What Changes

- **Contract drift tests**: pytest tests asserting `ml/schema.py` constants (categorical sets, numeric ranges, feature list, `REFERENCE_YEAR`) match backend `CarInput` and `app/ml_transformers` exactly, so silent divergence fails CI.
- **Shipped-artifact contract verification**: when `ml/models/latest.joblib` is present, a test loads it and verifies artifact keys, `feature_columns` ordering, and metadata completeness against the current schema contract (skipped automatically on fresh checkouts where the artifact is gitignored).
- **Model-runtime failure tests**: unit tests for missing-file, corrupt-file, and incomplete-artifact loads proving `model_runtime` degrades to a clean `/ready` 503 instead of crashing.
- **Finite-prediction guarantee**: a post-clamp guard in `valuation_service.predict_batch` that converts non-finite model outputs into a clean application error (problem-details 500) — never `NaN` in JSON — plus edge-range tests (oldest allowed year, maximum mileage) asserting finite, correctly ordered prices.
- **Evaluation hygiene**: the attribution `reference_sample` exported by `train.py` is drawn from the training split only (currently sampled from the full dataset including holdout rows); no metrics are invented or changed, the quality gate stays as-is, and no retrain is required for this change to be valid (the fix takes effect on the next natural retrain).
- **Limitations & results documentation**: a new `ml/README.md` recording verified holdout metrics (from `ml/metrics.json`), the reproduction command, and honest limitations (synthetic dataset, bounded 12-make/34-model catalog, `REFERENCE_YEAR=2026` freeze, artifact/class-path coupling).

Non-goals (explicitly out of scope): any Streamlit/UI work, new FastAPI endpoints, PostgreSQL/Docker changes, model retraining or architecture changes, new metrics, and refactoring the transformer module paths (which would invalidate the trained artifact).

## Capabilities

### New Capabilities
- `ml-pipeline-integrity`: Enforced agreement between the ML contract, backend validation, and served artifact; graceful model-loading and non-finite prediction failure modes; documented, reproducible evaluation with stated limitations.

### Modified Capabilities
<!-- None - openspec/specs/ is empty; no existing main specs to modify. -->

## Impact

- **Code**: `ml/train.py` (reference-sample source only), `backend/app/services/valuation_service.py` (finite guard only); no changes to schemas, transformers, model artifact format, API surface, or frontend.
- **Tests**: new `backend/tests/test_contract_drift.py`, `backend/tests/test_model_runtime.py`, edge-case additions to backend valuation tests, and `ml/test_artifact_contract.py`; existing suites unaffected.
- **Docs**: new `ml/README.md`.
- **Dependencies/Systems**: none added or upgraded; no retrain, migration, or deployment impact; artifact format remains backward compatible.
