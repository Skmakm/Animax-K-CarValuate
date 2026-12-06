## Why

A release-readiness review on 2026-12-06 found that every local quality gate passes (`make check`: 58 backend tests at 94% coverage, 25 ML tests, 15 frontend tests, lint/typecheck/build clean) but the same checks are red on GitHub: the last `CI` and `Deploy` runs on `main` both failed. The review also found repo-hygiene and security gaps that an interviewer or reviewer would hit first: unresolved merge-conflict markers in `.gitignore`, the superseded Streamlit prototype (with unsalted SHA-256 password storage) sitting at the repo root beside the production code, no server-side logout, rate limits that are hardcoded and keyed without proxy awareness, an unlocked refresh-token rotation, and tests that only ever run on SQLite while production is PostgreSQL.

## What Changes

- **Restore a green CI pipeline**: upgrade the vulnerable `certifi` pin failing `pip-audit`; diagnose and fix the vitest worker startup failure in the frontend job so Vitest, `npm audit`, the production build, and the downstream docker smoke job all execute and pass.
- **Make the Deploy workflow honest about missing secrets**: the Vercel frontend job skips with an explicit notice when `VERCEL_TOKEN` is unset (matching the existing `migrate` and `smoke` behaviour) instead of failing; adding the secret remains a manual provisioning step.
- **Isolate the legacy prototype**: move `app.py`, `auth.py`, `LinearRegressionModel.pkl`, `Cars.csv`, `Quikr_car.csv`, `requirements.txt`, and `Car Price Predictor.ipynb` into `legacy/` with a README stating it is unmaintained and not part of the platform.
- **Repair `.gitignore`**: replace the file containing unresolved merge-conflict markers with a single clean ruleset that keeps every existing ignore behaviour.
- **Add server-side logout**: an authenticated `POST /api/v1/auth/logout` that revokes all of the caller's active refresh-token families, and a frontend logout that calls it before clearing the local session.
- **Harden rate limiting**: limits read from `Settings` (`valuation_rate_limit`, `auth_rate_limit`) at request time instead of string literals in route decorators; client IP resolved from `X-Forwarded-For` only when the direct peer is a configured trusted proxy.
- **Make refresh-token rotation concurrency-safe**: the token row is locked for the duration of rotation so two simultaneous presentations of the same token cannot both succeed.
- **Run the backend suite against PostgreSQL in CI**: the test database becomes configurable via `TEST_DATABASE_URL` (SQLite remains the local default); the CI backend job points it at its Postgres service and any SQLite-only assumptions in the code or tests are fixed.

Non-goals (explicitly out of scope): retraining on real market data (the unused `Quikr_car.csv` has a different feature set and currency and deserves its own change), Redis-backed or cross-instance rate limiting, security headers, monitoring, new product features, and any change to the model artifact or its contract.

## Capabilities

### New Capabilities

`openspec/specs/` is empty because the earlier changes are not archived, so every capability here is written as a delta spec. `user-auth` and `rate-limiting` extend requirements first stated in the unarchived `build-production-carvaluate` change.

- `ci-pipeline-health`: The `CI` and `Deploy` workflows complete successfully on `main`, with no vulnerable pinned dependencies and secrets-missing deploy steps skipping cleanly.
- `repo-hygiene`: A conflict-free `.gitignore`, the legacy prototype isolated under `legacy/`, and documented Python/Node versions that match the pipeline.
- `user-auth`: Server-side session revocation on logout and concurrency-safe refresh-token rotation.
- `rate-limiting`: Configuration-driven limits keyed by the real client IP behind a trusted proxy.
- `test-database-parity`: The backend test suite runs against PostgreSQL in CI while staying on SQLite by default locally.

### Modified Capabilities

<!-- None - openspec/specs/ is empty; no archived main specs to modify. -->

## Impact

- **CI/CD**: `.github/workflows/ci.yml` (Node version, `TEST_DATABASE_URL`), `.github/workflows/deploy.yml` (secret-gated Vercel job), `backend/uv.lock` (certifi).
- **Backend code**: `backend/app/api/v1/auth.py`, `valuations.py` (limits, logout), `backend/app/core/config.py`, `rate_limit.py`, `main.py` (proxy trust), `backend/app/services/auth_service.py` (row lock, family revocation).
- **Frontend**: `frontend/src/lib/api.ts` and `frontend/src/features/auth/AuthProvider.tsx` (logout call).
- **Tests**: new tests for logout, proxy-aware keying, and settings-driven limits; a PostgreSQL-only concurrency test; `backend/tests/conftest.py` database selection.
- **Repository layout**: root-level legacy files move to `legacy/`; `.gitignore` rewritten; `README.md`, `backend/.env.example`, `docker-compose.yml` updated.
- **No breaking API changes**: logout is additive; existing rate-limit values are unchanged by default; no migration, retrain, or artifact change.
