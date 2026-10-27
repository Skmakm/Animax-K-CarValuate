## Context

CarValuate is a greenfield car-price-valuation platform. The repo contains only OpenSpec scaffolding — no code exists yet. Stakeholder requirements (confirmed with owner):

- Full-stack web app: React SPA + FastAPI backend + ML price prediction + user accounts.
- ML: Python, scikit-learn/XGBoost.
- Frontend: React + Vite + Tailwind.
- Deployment target: **Vercel** (frontend first-class; backend containerizable elsewhere if needed).

Constraints: single repo (monorepo), single engineer + AI agent building incrementally, must be deployable at industry standard (CI, tests, docs, env config, health checks).

## Goals / Non-Goals

**Goals:**
- Production-grade FastAPI service exposing a trained XGBoost valuation model with validation, confidence range, and feature attributions.
- Polished React SPA: valuation form → animated price result → history dashboard, auth-protected.
- JWT auth with refresh tokens; quotes persisted per user.
- Full test suites (backend ≥80% coverage target, frontend component tests) and quality gates (ruff, mypy, eslint, tsc).
- GitHub Actions CI; Dockerized backend; Vercel deployment for frontend; env-driven config.
- Reproducible ML training pipeline with tracked metrics and versioned artifacts.
- One-command local dev via docker-compose (postgres + backend + frontend).

**Non-Goals:**
- Real-time market data ingestion / third-party pricing APIs (v1 uses bundled dataset).
- Payments, multi-tenancy, admin CMS, i18n.
- Deep learning models; XGBoost + scikit-learn suffice for tabular data.
- Native mobile apps.
- Kubernetes deployment (Docker + Vercel + managed Postgres is the v1 ceiling).

## Decisions

### D1: Monorepo layout
```
backend/            FastAPI app (app/, tests/, alembic/)
  app/api/          routers (v1)
  app/core/         config, security, logging, errors
  app/db/           SQLAlchemy models, session
  app/schemas/      Pydantic v2
  app/services/     valuation, quotes, auth services
frontend/           React + Vite + Tailwind (src/, tests)
ml/                 train.py, data/, features.py, evaluate.py, metrics.json, models/
.github/workflows/  ci.yml, deploy.yml
docker-compose.yml  postgres + backend + frontend dev
```
*Why*: single repo simplifies CI and cross-cutting changes; clear separation keeps deploy units independent.

### D2: ML — XGBoost as primary model, scikit-learn Pipeline
- Preprocessing: `ColumnTransformer` (one-hot for categoricals, passthrough/ordinal for numerics) inside a single `Pipeline` so inference applies identical transforms.
- Model artifact: `joblib`-serialized pipeline + `metadata.json` (feature list, training metrics, version, sklearn/xgboost versions) under `ml/models/`; loaded once at app startup (singleton) to keep serverless warm starts fast.
- Confidence range: quantile regression via two auxiliary XGBoost models (q10/q90) — simple, robust for tabular data. *Alternative rejected*: conformal prediction (more rigor but more complexity than v1 needs).
- Attributions: permutation importance computed at request time on the single row (cheap, model-agnostic). *Alternative rejected*: SHAP (dependency weight; can add later behind same interface).
- Dataset: bundled curated used-car dataset (CSV) with schema validation via pandas assertions; contract tests pin expected columns.
- Quality gate: training fails if R² < 0.80 or MAPE > 12% on holdout (thresholds tuned to dataset reality during implementation).

### D3: Backend — FastAPI, SQLAlchemy 2.0, Pydantic v2
- Router prefix `/api/v1`. Endpoints: `POST /valuations`, `POST /valuations/batch`, `GET /valuations/history`, `POST /auth/register`, `POST /auth/login`, `POST /auth/refresh`, `GET /health`, `GET /ready`.
- Auth: JWT access (15 min) + refresh (7 days, rotating, stored hashed in DB). Passwords: bcrypt via `passlib`. *Why not sessions*: SPA + potential serverless backend favors tokens.
- DB: PostgreSQL in prod (`DATABASE_URL`), SQLite for unit tests; Alembic migrations kept Postgres-compatible.
- Errors: consistent JSON problem-details shape via global exception handlers; request ID middleware; `structlog` JSON logging in prod.
- Rate limiting: slowapi (IP + user based) on valuation and auth endpoints.
- Model loading: startup event reads `ML_MODEL_PATH` (default `ml/models/latest.joblib`); `/ready` returns 503 if model or DB unavailable.

### D4: Frontend — React 18 + Vite 5 + TailwindCSS
- State/data: TanStack Query for API calls; React Router v6 for routes (`/`, `/login`, `/register`, `/dashboard`, result page).
- Auth: access token in memory, refresh token in httpOnly cookie handled by backend, silent refresh via Query interceptor on 401. *Fallback if cookies complicate cross-domain Vercel setup*: refresh token in localStorage with shortened TTL — decided at implementation, documented in code.
- Result UX: animated price counter, min–max confidence band, top feature attributions bar chart (recharts), shareable quote permalink by id.
- Forms: react-hook-form + zod schemas mirrored from backend Pydantic models.
- a11y: semantic HTML, focus states, keyboard-navigable; Lighthouse ≥90 target on landing.

### D5: Deployment — Vercel frontend, Docker backend
- Frontend: Vercel project at repo root (`frontend/`), `vercel.json` with SPA rewrites, env `VITE_API_URL`.
- Backend: multi-stage Dockerfile (slim, non-root), image published to GHCR by CI; deployable to any container host (Render/Railway/Fly) — keeps Vercel as the user-facing surface while backend remains portable. *Alternative rejected*: FastAPI-as-Vercel-functions — model artifact size and cold starts make dedicated container more reliable for v1.
- Managed Postgres (e.g., Neon/Supabase) via `DATABASE_URL`; Alembic runs in release step.
- Config strictly via env vars; `.env.example` committed, secrets never.

### D6: CI/CD — GitHub Actions
- `ci.yml` (PRs): backend job (ruff, mypy, pytest+cov), frontend job (eslint, tsc, vitest, build), ml job (train smoke run on sample data, quality gate).
- `deploy.yml` (main): build+push backend image to GHCR, deploy frontend to Vercel (vercel CLI with `VERCEL_TOKEN` secret), run Alembic against prod DB before backend rollout.
- Rollback: redeploy previous image tag; Alembic downgrade path documented.

### D7: Testing strategy
- Backend: pytest + httpx AsyncClient (in-process API tests), SQLite + fakeredis where needed; coverage gate 80% via `--cov-fail-under`.
- Frontend: Vitest + Testing Library; mock service worker for API mocks; CI runs `tsc --noEmit`.
- ML: pytest checks artifact loads, predictions are positive and ordered sensibly (newer car ⇒ higher price, all else equal).
- E2E smoke (optional stretch): Playwright one happy-path test.

## Risks / Trade-offs

- [Dataset quality drives prediction quality] → Contract-test the dataset schema; document dataset provenance; keep model interface swappable to plug better data later.
- [Model artifact size slows cold starts / bloates image] → Serialize pipeline only (not training data); compress; measure in CI.
- [JWT + httpOnly cookie cross-domain (Vercel ↔ backend host) friction] → CORS allowlist with credentials; documented fallback to localStorage refresh tokens.
- [SQLite/Postgres drift in migrations] → CI job runs migrations against a real Postgres service container.
- [Single engineer scope creep] → Non-goals enforced; tasks.md sequenced so each phase ships something runnable.
- [XGBoost/libgomp issues on slim Docker] → Use `python:3.11-slim` + explicit libgomp1 install; verified in CI build stage.

## Migration Plan

Greenfield — no existing deployments to migrate. Rollout order:
1. Merge backend + ML with CI green → deploy backend container to staging host.
2. Run Alembic baseline migration against staging/prod DB.
3. Connect frontend on Vercel (preview) → smoke test → production.
4. Rollback: redeploy prior image tag / Vercel rollback; DB forward-only with additive migrations policy.

## Open Questions

- Final dataset source/licensing for used-car prices (bundled CSV chosen at implementation; must permit redistribution).
- Refresh-token storage (cookie vs localStorage) — resolve during D4 implementation based on final backend host.
- Managed Postgres provider choice (Neon vs Supabase) at deploy time — both work with `DATABASE_URL`.
