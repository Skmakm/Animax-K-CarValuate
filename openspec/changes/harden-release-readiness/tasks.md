## 1. CI pipeline health

- [x] 1.1 In `backend/`, run `uv lock --upgrade-package certifi`, then confirm `uv run pip-audit --skip-editable` exits 0 locally
- [x] 1.2 Reproduce the vitest worker failure locally under the CI Node version (e.g. `npx -y node@20` inside `frontend/`), and record the outcome
- [x] 1.3 Apply the fix indicated by 1.2 (expected: pin `node-version` to the current LTS in `.github/workflows/ci.yml` and `deploy.yml`), and confirm `npm run test -- --run` passes under that version
- [x] 1.4 In `deploy.yml`, gate the `frontend` job's Vercel steps on `secrets.VERCEL_TOKEN != ''` with an explicit skip notice, mirroring the `migrate` and `smoke` jobs
- [ ] 1.5 Push to `main` and confirm the `CI` workflow is green, including the `npm audit`, `Build`, and docker smoke steps that were previously skipped
- [ ] 1.6 (Owner) Add the `VERCEL_TOKEN` secret, re-run `Deploy`, and confirm the frontend job deploys

## 2. Repository hygiene

- [x] 2.1 Rewrite `.gitignore` as a single conflict-free ruleset that preserves all current ignore behaviour
- [x] 2.2 Add a test in `backend/tests/` asserting `.gitignore` has no conflict markers and that representative paths are / are not ignored via `git check-ignore`
- [x] 2.3 `git mv` `app.py`, `auth.py`, `LinearRegressionModel.pkl`, `Cars.csv`, `Quikr_car.csv`, `requirements.txt`, and `Car Price Predictor.ipynb` into `legacy/` (plus `assets/logo.png`, used only by the prototype)
- [x] 2.4 Add `legacy/README.md` describing the prototype as unmaintained and noting its unsalted SHA-256 password storage
- [x] 2.5 Confirm the Dockerfile, workflows, `Makefile`, and `docker-compose.yml` reference nothing under `legacy/`, and update `backend/.env.example` and `README.md` for `TRUSTED_PROXY_HOSTS`
- [x] 2.6 Update the root README prerequisites to the Python version used by CI and the backend image, and add a test or documented check that keeps them in agreement

## 3. Server-side logout

- [x] 3.1 Add `revoke_all_for_user(db, user_id)` to `backend/app/services/auth_service.py`, revoking every active refresh-token row for the user
- [x] 3.2 Add `POST /api/v1/auth/logout` (authenticated, rate limited, 204) to `backend/app/api/v1/auth.py`
- [x] 3.3 Add backend tests: refresh token rejected after logout, logout with no active tokens returns 204, unauthenticated logout returns 401 and revokes nothing
- [x] 3.4 Update `frontend/src/lib/api.ts` / `AuthProvider.tsx` so logout calls the endpoint best effort and always clears the local session and query cache
- [x] 3.5 Add frontend tests for the logout request being sent and for logout succeeding offline

## 4. Rate-limit hardening

- [x] 4.1 Replace the string-literal limits in `auth.py` and `valuations.py` with request-time lookups of `auth_rate_limit` / `valuation_rate_limit` (batch keeps its lower multiple of the valuation limit)
- [x] 4.2 Add `trusted_proxy_hosts` (env `TRUSTED_PROXY_HOSTS`, comma-separated, default empty) to `backend/app/core/config.py`
- [x] 4.3 Update `_client_key` in `backend/app/core/rate_limit.py` to use the client address from `X-Forwarded-For` only when the direct peer is a trusted proxy
- [x] 4.4 Add tests: configured limit is enforced; defaults unchanged; trusted proxy keying; untrusted sender cannot choose its key
- [x] 4.5 Document `TRUSTED_PROXY_HOSTS` in the README environment table and `.env.example`

## 5. Concurrency-safe refresh rotation

- [ ] 5.1 Change the refresh-token lookup in `rotate_refresh_token` to `select(...).with_for_update()`
- [ ] 5.2 Add a PostgreSQL-only test (skipped with a reason on SQLite) that holds the row lock in one session and asserts a concurrent rotation blocks, then returns 401
- [ ] 5.3 Confirm the existing replay-detection tests still pass

## 6. PostgreSQL test parity

- [ ] 6.1 In `backend/tests/conftest.py`, use `TEST_DATABASE_URL` when set, otherwise a temporary SQLite file; keep ignoring the application `DATABASE_URL`
- [ ] 6.2 In `.github/workflows/ci.yml`, set `TEST_DATABASE_URL` to the backend job's Postgres service for the pytest step
- [ ] 6.3 Run the suite against a local PostgreSQL instance and fix any SQLite-only assumptions (naive datetimes, locking, type differences) without changing API behaviour
- [ ] 6.4 Add a skip helper so database-specific tests report an explicit reason on SQLite

## 7. Verification

- [ ] 7.1 Run `make check` locally and confirm all gates pass with coverage at or above 80%
- [ ] 7.2 Run the backend suite with `TEST_DATABASE_URL` pointing at PostgreSQL and confirm it passes with the concurrency test executed
- [ ] 7.3 Push to `main` and confirm both `CI` and `Deploy` complete successfully (Deploy with secrets configured or skipping cleanly)
