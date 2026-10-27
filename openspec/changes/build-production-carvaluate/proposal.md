## Why

The CarValuate repository is currently an empty scaffold with no working product. To deliver a fully functional, industry-level, deploy-ready car valuation platform, we need to build the complete system end-to-end: an ML-powered price prediction service, a production-grade backend API, a polished web frontend, and the CI/CD + infrastructure needed to ship it to production (Vercel for the frontend/API, managed Postgres, containerized backend).

## What Changes

- **Monorepo structure**: `backend/` (FastAPI service), `frontend/` (React + Vite + Tailwind SPA), `ml/` (training pipeline + model artifacts), shared tooling at root.
- **ML pipeline**: Car price prediction model (XGBoost + scikit-learn baseline), reproducible training script, dataset ingestion/validation, model evaluation with metrics (MAE/RMSE/MAPE/R²), versioned model artifacts, and inference module used by the API.
- **Backend API (FastAPI)**: REST endpoints for valuation, health/readiness, quote history; JWT auth (register/login) with refresh tokens; Pydantic v2 request/response schemas; SQLAlchemy 2.0 ORM with Alembic migrations on PostgreSQL; rate limiting; structured logging; CORS; error handling per RFC 7807-style problem details.
- **Frontend (React + Vite + Tailwind)**: Landing page, valuation form (make/model/year/mileage/fuel/transmission/etc.), price result with confidence range and feature attributions, quote history dashboard, auth pages, dark/light theme, responsive design, API client with typed responses.
- **Database**: PostgreSQL schema for users, valuation quotes, and request audit; SQLite fallback for local dev/test.
- **Testing**: Pytest (unit + integration + API tests with coverage gate), Vitest + React Testing Library for frontend, model quality tests.
- **Code quality**: Ruff + mypy (backend), ESLint + Prettier + TypeScript strict (frontend), pre-commit hooks.
- **CI/CD**: GitHub Actions pipeline (lint, typecheck, test, build, frontend deploy to Vercel, backend Docker image build/publish).
- **Deployment**: Dockerfile + docker-compose for backend; Vercel config for frontend (and optionally FastAPI via serverless); env-driven configuration with `.env.example`; health checks.
- **Docs**: README with quickstart, architecture overview, API reference (auto-generated OpenAPI/Swagger), runbooks.

## Capabilities

### New Capabilities
- `ml-training-pipeline`: Dataset ingestion, validation, preprocessing, XGBoost model training, evaluation metrics, and versioned model artifact export.
- `valuation-api`: REST API exposing car price prediction (single + batch), confidence ranges, feature attributions, and input validation.
- `user-auth`: Email/password registration, login, JWT access/refresh tokens, protected routes/endpoints.
- `quote-history`: Persistence and retrieval of users' past valuation quotes via API and dashboard UI.
- `web-frontend`: React SPA with valuation flow, results view, auth flow, history dashboard, theming, and responsive layout.
- `observability-health`: Health/readiness endpoints, structured request logging, and error taxonomy.
- `ci-cd-deployment`: GitHub Actions workflows, Docker packaging, Vercel deployment, environment configuration.
- `developer-experience`: Local dev setup (docker-compose), seed scripts, lint/typecheck/test tooling, pre-commit, docs.

### Modified Capabilities
<!-- None - no existing specs to modify. -->

## Impact

- **Code**: Entire repository built from scratch (backend, frontend, ml, infra, docs).
- **Dependencies**: Python 3.11+ (FastAPI, SQLAlchemy 2, XGBoost, scikit-learn, Pydantic v2, Alembic, PyJWT), Node 20+ (React 18, Vite 5, TailwindCSS 3, TanStack Query, React Router).
- **Systems**: PostgreSQL (managed in prod, container locally), Vercel project for frontend, container registry for backend image.
- **APIs**: New public REST API `/api/v1/*` documented via OpenAPI.
- **Risk**: Cold-start build — mitigated by incremental task ordering (backend/ML core first, frontend second, infra last).
