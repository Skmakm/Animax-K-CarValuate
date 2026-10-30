## Context

Audit (2026-10-27) findings this design responds to: preprocessing already lives inside one versioned joblib artifact (`ml/train.py` builds a single sklearn `Pipeline`; the API loads it via `model_runtime` and scores raw feature rows — train/inference parity is structural, not configured). Residual gaps: (1) the input contract is hand-maintained in three places (`ml/schema.py`, backend `CarInput` regex/ranges, frontend zod) with no drift check; (2) `REFERENCE_YEAR = 2026` is defined independently in `ml/schema.py:13` and `backend/app/ml_transformers.py:16`; (3) the shipped `ml/models/latest.joblib` is never validated against the current code contract; (4) corrupt-artifact handling in `model_runtime.load_model` has no tests; (5) `valuation_service.predict_batch` clamps ordering/positivity but a pathological `NaN` from the model would serialize into JSON; (6) the attribution `reference_sample` is drawn from the full dataset (`train.py` samples `df_full`), so holdout rows leak into the exported background; (7) verified metrics and limitations are not documented together. Constraints: application behavior, API surface, and the trained artifact are frozen; the artifact is gitignored and CI retrains it; `ml_transformers` class paths must not move (pickle references).

## Goals / Non-Goals

**Goals:**
- Make silent contract drift impossible to miss (failing tests, not review diligence).
- Prove graceful model-load failure modes and finite, ordered predictions with tests.
- Stop evaluation-set rows from influencing anything exported with the artifact.
- Document verified evaluation results and honest limitations in one place.

**Non-Goals:**
- Any UI, Streamlit, FastAPI-endpoint, database, Docker, or deployment change.
- Retraining the model now, changing model architecture/hyperparameters, metrics, or gate thresholds.
- Unifying the three contract copies via imports/refactor (would invalidate the artifact and couple packages).
- Frontend zod drift testing (no JS test runner in pytest scope; documented as a known gap instead).

## Decisions

- **D1: Equality drift tests instead of shared constants.** A pytest module imports `ml/schema.py` by path and asserts exact equality with backend `CarInput` bounds/regex-extracted categorical sets and `ml_transformers.REFERENCE_YEAR`. Alternative — single source of truth via import — rejected: backend and `ml/` are separate code roots, and the joblib artifact pickles `ml_transformers` by module path; adding cross-imports there risks breaking unpickling in the slim container. The tests document the coupling instead of removing the duplication.
- **D2: Skip-when-absent shipped-artifact test.** `ml/test_artifact_contract.py` runs only when `ml/models/latest.joblib` exists (local/post-train); in CI the artifact is gitignored so it skips — CI's `ml` job already retrains and the smoke suite validates a freshly trained artifact. Alternative — training in the backend test job — rejected: duplicates work and slows the suite for little gain.
- **D3: Finite guard as an application error, not silent clamp.** After existing clamps, non-finite values raise `AppError("Valuation produced an invalid result.")` → problem-details 500. Alternatives: clamping `NaN` to 0 (masks model bugs, returns a fake price) or returning `null` fields (breaks the response contract). A 500 with request-ID correlation is the honest failure mode; JSON `NaN` is invalid JSON and would break strict clients.
- **D4: Train-only `reference_sample`.** `export_artifact` samples from `X_train`-aligned rows instead of `df_full`. Takes effect on the next natural retrain; the current artifact remains valid (key set unchanged, background provenance is advisory for attribution scale only). A test asserts `reference_sample ⊆ train rows` using the seeded split.
- **D5: Corrupt-artifact test uses synthetic bytes, not a committed broken fixture.** Tests write garbage to `tmp_path` (no binary fixtures in git, no size/maintenance cost).
- **D6: `ml/README.md` as the single documentation point.** Mirrors `ml/metrics.json` values verbatim (version, sklearn/xgboost, metrics), the `make ml-train` reproduction path, and the limitation list from the spec. The root README already links the ML section; one added link, no duplication.

## Risks / Trade-offs

- [Drift tests import `ml/schema.py` from backend tests via path insertion] → brittle if `ml/` moves; acceptable at this repo size, and failure is loud (import error), not silent.
- [Regex-to-set extraction in drift test is slightly indirect] → keeps `CarInput` unchanged (frozen API surface); the test fails on both added and removed values.
- [Finite guard changes behavior for pathological inputs from "invalid JSON 200" to "clean 500"] → strictly better; no valid input path can trigger it (log-transformed XGBoost outputs are finite in practice).
- [Reference-sample change creates a transient inconsistency: shipped artifact background includes holdout rows until next retrain] → documented in `ml/README.md`; attribution percentages are advisory UI hints, not metrics.
- [No frontend zod drift coverage] → recorded in `ml/README.md` limitations; a future change can generate or cross-check the zod schema.

## Migration Plan

Additive only: new test files, `ml/README.md`, a guard clause in `valuation_service.predict_batch`, and a source switch in `train.export_artifact`. No migration, no retrain required, no deploy-order concerns. Rollback = revert the commit. The next `make ml-train` (or CI deploy retrain) picks up D4 automatically.

## Open Questions

- None blocking. (Optional, deferred: generating frontend zod from `ml/schema.py` in a future change.)
