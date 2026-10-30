## 1. Contract drift tests

- [x] 1.1 Create `backend/tests/test_contract_drift.py` importing `ml/schema.py` via repo-root path; assert `MODEL_INPUT_FEATURES` ordering, categorical sets (make/model/fuel/transmission/body), numeric bounds (year, mileage, engine_capacity, owner_count), and `REFERENCE_YEAR` equality between `ml/schema.py`, backend `CarInput`, and `app/ml_transformers.py`
- [x] 1.2 Verify the drift test fails when a temporary divergence is introduced (e.g. locally edit one bound, observe failure, revert)

## 2. Shipped artifact contract verification

- [x] 2.1 Create `ml/test_artifact_contract.py` that skips with an explicit reason when `ml/models/latest.joblib` is absent, and otherwise loads it and asserts required keys, `feature_columns == MODEL_INPUT_FEATURES` (order-sensitive), fitted pipelines, and metadata completeness (`sklearn`, `xgboost`, `seed`, `metrics` keys)
- [x] 2.2 Add the new test file to the ML pytest invocation used by the Makefile/CI (verify `make ml-test` picks it up)

## 3. Model-runtime failure tests

- [x] 3.1 Create `backend/tests/test_model_runtime.py` covering: nonexistent path → diagnostic status + `RuntimeError` from `get_artifact()`; corrupt bytes file in `tmp_path` → load-failure diagnostic; artifact dict missing a required key → missing-keys diagnostic; valid reload → `model_status() == "ok"`
- [x] 3.2 Confirm the `/ready` 503 path still passes (existing monkeypatch test) and that the new unit tests restore the real artifact state for the shared `client` fixture

## 4. Finite-prediction guard

- [x] 4.1 Add a finite check after the existing clamps in `valuation_service.predict_batch` raising `AppError("Valuation produced an invalid result.")` for any non-finite point/low/high value
- [x] 4.2 Add unit tests: monkeypatched `model_runtime._artifact` with pipelines returning `NaN` → expect `AppError`; API-level edge tests for year=1950/mileage=1,500,000 and year=2027 asserting finite, ordered `price_low <= price <= price_high`
- [x] 4.3 Re-run backend suite with coverage gate (`make backend-test`) and confirm no regression

## 5. Evaluation hygiene

- [x] 5.1 Change `train.export_artifact` to draw `reference_sample` from the training split only (align with the seeded `train_test_split`), keeping artifact keys and sizes unchanged
- [x] 5.2 Add a training test asserting every exported `reference_sample` row is a training-split row (and none appear in the holdout), plus rerun of the existing determinism test
- [x] 5.3 Run `make ml-train` locally to regenerate the artifact under the new rule and verify `make ml-test` passes (no gate change expected)

## 6. Documentation

- [x] 6.1 Create `ml/README.md` with: verified metrics + artifact/library versions copied from `ml/metrics.json` and `ml/models/metadata.json`, reproduction commands (`make ml-train`, `make ml-test`), and limitations (synthetic data, 12-make/34-model catalog with hard validation, frozen `REFERENCE_YEAR=2026` incl. year-2027 semantics, retrain-after-transformer-change rule, frontend zod contract not auto-checked)
- [x] 6.2 Link `ml/README.md` from the root README's ML model section (single line, no content duplication)

## 7. Verification

- [x] 7.1 Run `make check` end-to-end (backend lint/test, ML tests, frontend gates, build) and record results
