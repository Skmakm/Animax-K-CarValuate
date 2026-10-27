## 1. Repo scaffolding & tooling

- [x] 1.1 Create monorepo layout (`backend/`, `frontend/`, `ml/`), root `.gitignore`, `README.md` skeleton, `Makefile` with `check` target
- [x] 1.2 Init backend project: `pyproject.toml` (FastAPI, uvicorn, SQLAlchemy 2, Pydantic v2, Alembic, PyJWT, passlib[bcrypt], structlog, slowapi, httpx, pytest), ruff + mypy config, `.env.example`
- [x] 1.3 Init frontend project: Vite React-TS template, TailwindCSS, ESLint + Prettier + strict tsconfig, `.env.example` with `VITE_API_URL`
- [x] 1.4 Add pre-commit hooks (ruff, mypy, eslint, prettier) and verify `make check` runs all suites

## 2. ML pipeline

- [x] 2.1 Add curated used-car dataset (CSV) to `ml/data/` with provenance/license documented
- [x] 2.2 Implement dataset loading + schema validation with contract tests (columns, types, ranges)
- [x] 2.3 Implement preprocessing/feature engineering in a scikit-learn `Pipeline` (ColumnTransformer: one-hot categoricals, numeric passthrough; car_age derived feature)
- [x] 2.4 Implement `ml/train.py`: deterministic split (seed), XGBoost training, quantile q10/q90 models, holdout metrics (MAE/RMSE/MAPE/R²)
- [x] 2.5 Add quality gate (fail if R² < 0.80 or MAPE > 12%), write `ml/metrics.json`, export versioned `ml/models/latest.joblib` + `metadata.json`
- [x] 2.6 Implement inference module (load pipeline + quantile models, predict, permutation attributions) with unit tests (positive prices, q10 ≤ point ≤ q90, newer-car ⇒ higher-price sanity)

## 3. Backend core

- [x] 3.1 Build FastAPI app factory, `/api/v1` router, settings via env (fail-fast on missing `SECRET_KEY`/`DATABASE_URL`)
- [x] 3.2 Add SQLAlchemy 2.0 models (users, quotes, refresh_tokens, request audit) + Alembic baseline migration (Postgres-compatible, tested against Postgres in CI)
- [x] 3.3 Implement global error handling (problem-details shape), request-ID middleware, structlog JSON logging
- [x] 3.4 Implement `GET /health` and `GET /ready` (DB + model checks, 503 with failing component)

## 4. Auth

- [x] 4.1 Implement register endpoint (bcrypt cost ≥ 12, 409 on duplicate email) + tests
- [x] 4.2 Implement login issuing access (15 min) + rotating refresh (7 days, hashed in DB) tokens + tests
- [x] 4.3 Implement refresh endpoint with rotation + replay detection (token-family revocation) + tests
- [x] 4.4 Add JWT dependency for protected routes (401 + WWW-Authenticate on failure) and rate limiting on auth endpoints

## 5. Valuation API

- [x] 5.1 Define Pydantic v2 schemas (CarInput with constraints, ValuationResult, Attributions, BatchRequest ≤ 50)
- [x] 5.2 Implement `POST /api/v1/valuations` (single: price, band, attributions, model version) wired to inference singleton + tests
- [x] 5.3 Implement `POST /api/v1/valuations/batch` (limit 50, ordered results) + tests
- [x] 5.4 Add rate limiting to valuation endpoints (429 + Retry-After) and OpenAPI examples; verify `/docs` and `/redoc`

## 6. Quote history

- [x] 6.1 Persist quotes for authenticated users (inputs, outputs, model_version, timestamps) + tests
- [x] 6.2 Implement `GET /api/v1/valuations/history` (pagination, newest-first, user isolation) + `GET /api/v1/valuations/{id}` (404 for foreign quotes) + tests
- [x] 6.3 Add seed script: demo user + sample quotes

## 7. Frontend

- [x] 7.1 Build app shell: React Router routes (`/`, `/login`, `/register`, `/dashboard`, `/valuation/:id`), layout, dark/light theme with persistence
- [x] 7.2 Build typed API client (env-based base URL, error normalization, silent refresh-on-401 interceptor) + unit tests
- [x] 7.3 Build valuation form (react-hook-form + zod mirroring backend rules, inline errors, mobile-responsive)
- [x] 7.4 Build result view (animated price, confidence band, recharts attributions, save-quote/new-valuation actions)
- [x] 7.5 Build auth pages (login/register, post-auth redirect to origin route, error states)
- [x] 7.6 Build history dashboard (paginated list, detail view, empty state) protected by auth guard
- [x] 7.7 Build landing page (hero, how-it-works, CTA) and 404; verify keyboard nav + Lighthouse ≥90 spot check
- [x] 7.8 Frontend test suite: form validation, result rendering, auth flow, dashboard isolation via MSW mocks

## 8. Integration & local dev

- [x] 8.1 Add `docker-compose.yml` (postgres + backend with hot reload + frontend dev) and README quickstart
- [x] 8.2 End-to-end smoke pass: register → valuation → history → refresh flow works locally via compose
- [x] 8.3 Backend coverage ≥ 80% enforced via `--cov-fail-under`; fix gaps

## 9. CI/CD & deployment

- [x] 9.1 Add `ci.yml` PR workflow: backend (ruff, mypy, pytest+cov vs Postgres service), frontend (eslint, tsc, vitest, build), ML smoke train on sample data
- [x] 9.2 Add multi-stage backend `Dockerfile` (slim, non-root, libgomp1) with `GET /health` verified at build/test in CI
- [x] 9.3 Add `deploy.yml`: on main — build+push image to GHCR, run `alembic upgrade head` against target DB, deploy frontend to Vercel via `VERCEL_TOKEN`
- [x] 9.4 Add `vercel.json` (SPA rewrites) and document Vercel env vars (`VITE_API_URL`, API CORS allowlist for the Vercel domain)
- [x] 9.5 Write deployment + rollback runbook in README; verify production smoke (health, valuation, register)

## 10. Hardening & polish

- [x] 10.1 Security pass: CORS allowlist, no secrets in logs, dependency audit (pip-audit / npm audit) in CI
- [x] 10.2 Performance pass: model load timing, p95 valuation latency check, frontend bundle size budget
- [x] 10.3 Final docs sweep: architecture diagram (mermaid), API reference link, env var table, contribution notes
- [x] 10.4 Full `make check` green end-to-end and all spec scenarios verified against implementation
