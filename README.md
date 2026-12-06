# CarValuate

[![CI](https://github.com/Skmakm/Animax-K-CarValuate/actions/workflows/ci.yml/badge.svg)](https://github.com/Skmakm/Animax-K-CarValuate/actions/workflows/ci.yml)
[![Deploy](https://github.com/Skmakm/Animax-K-CarValuate/actions/workflows/deploy.yml/badge.svg)](https://github.com/Skmakm/Animax-K-CarValuate/actions/workflows/deploy.yml)

ML-powered used-car price valuation platform. FastAPI + XGBoost backend, React + Vite + Tailwind frontend, deployed to Vercel (frontend) and any container host (backend).

**Live demo: [animax-k-carvaluate.vercel.app](https://animax-k-carvaluate.vercel.app)**. Demo login: `demo@carvaluate.io` / `DemoPass123!` (or value a car without an account).
API docs: [carvaluate-api.onrender.com/docs](https://carvaluate-api.onrender.com/docs)

> The backend runs on Render's free tier and sleeps when idle, so the first request after a quiet spell can take 30–60 s. After that it responds in well under a second.

## Quickstart (no Docker)

Prerequisites: [uv](https://docs.astral.sh/uv/) (manages Python 3.12 automatically — the version CI and the Docker image use), Node 24+ (the test environment's jsdom requires `^22.22.2 || ^24.15.0 || >=26`).

```bash
make install                 # backend (uv) + frontend (npm)
cp backend/.env.example backend/.env   # then edit values
make ml-train                # train model -> ml/models/latest.joblib
make seed                    # optional: demo user + sample quotes
make dev                     # backend :8000 + frontend :5173
```

Demo credentials after seeding: `demo@carvaluate.io` / `DemoPass123!`

## Quickstart (Docker)

```bash
docker compose up --build
```

Starts Postgres (5432), backend (8000, hot reload), frontend (5173).

## Architecture

```mermaid
flowchart LR
    subgraph Client
        SPA["React SPA<br/>(Vercel)"]
    end
    subgraph Backend["FastAPI container (GHCR image)"]
        API["/api/v1<br/>auth + valuations"]
        ENGINE["Valuation engine<br/>(XGBoost pipeline)"]
    end
    DB[("PostgreSQL<br/>(Neon/Supabase)")]

    SPA -- "HTTPS /api/v1" --> API
    API --> DB
    API -- "loads at startup" --> ENGINE
    TRAIN["ml/train.py<br/>(CI quality gate)"] -- "latest.joblib" --> ENGINE
```

- `backend/` — FastAPI app: auth (JWT, rotating refresh), valuation API, quote history, health/readiness, structured logging.
- `ml/` — dataset, training pipeline (`train.py`), contract tests, model artifacts (transformers live in `backend/app/ml_transformers.py` so served artifacts unpickle cleanly).
- `frontend/` — React 18+ + Vite + Tailwind SPA: valuation flow, results, dashboard, auth.
- `.github/workflows/` — `ci.yml` (PR gates), `deploy.yml` (image publish, DB migration, Vercel deploy).
- `legacy/` — the original Streamlit prototype, kept for reference only; unmaintained and not built by CI (see `legacy/README.md`).

## Contributing

1. Branch from `main`; keep changes scoped.
2. `make check` must pass locally (same gates as CI): ruff, mypy, pytest (coverage >= 80%), eslint, tsc, vitest, builds, ML contract tests.
3. Retrain the model with `make ml-train` if you touch `ml/` or `backend/app/ml_transformers.py`; the quality gate (R2 >= 0.80, MAPE <= 12%) runs in CI.
4. Migrations must be additive; include a downgrade path.

## API reference

Interactive docs are served by the backend at `/docs` (Swagger UI) and `/redoc`; the raw spec is at `/openapi.json`.

## Environment variables

| Variable | Where | Description |
|---|---|---|
| `SECRET_KEY` | backend | JWT signing key (required; fail-fast if missing) |
| `DATABASE_URL` | backend | Postgres DSN (required in prod; defaults to local SQLite for tests/dev) |
| `ACCESS_TOKEN_EXPIRE_MINUTES` | backend | default 15 |
| `REFRESH_TOKEN_EXPIRE_DAYS` | backend | default 7 |
| `CORS_ORIGINS` | backend | comma-separated allowlist |
| `ML_MODEL_PATH` | backend | default `ml/models/latest.joblib` |
| `ENV` | backend | `local` \| `staging` \| `production` |
| `VALUATION_RATE_LIMIT` / `AUTH_RATE_LIMIT` | backend | Rate limits per client address (default `30/minute`, `10/minute`) |
| `TRUSTED_PROXY_HOSTS` | backend | Comma-separated proxy addresses/CIDRs whose `X-Forwarded-For` is trusted; empty ignores the header |
| `VITE_API_URL` | frontend | Backend base URL, e.g. `https://api.carvaluate.io` |

See `backend/.env.example` and `frontend/.env.example`.

## Testing & quality gates

```bash
make check   # ruff, mypy, pytest (cov >= 80%), eslint, tsc, vitest, builds
```

## Deployment

- **Frontend → Vercel**: import repo, root dir `frontend/`, env `VITE_API_URL`. `vercel.json` handles SPA rewrites. `deploy.yml` automates production deploys via `VERCEL_TOKEN`.
- **Backend → container host** (Render/Railway/Fly/any): image built by CI and pushed to GHCR (`ghcr.io/<owner>/carvaluate-backend`). The deploy workflow retrains the model (same quality gate as CI) into the build context, so every pushed image ships with the model artifact and reports `model: ok` on `/ready`. Migrations run via `alembic upgrade head` **before** the image push when `PROD_DATABASE_URL` is set (skipped cleanly otherwise).
- **Database**: managed Postgres (Neon/Supabase) via `DATABASE_URL`.
- **CORS**: set `CORS_ORIGINS` on the backend to your Vercel domain(s), e.g. `https://carvaluate.vercel.app,https://your-custom-domain.com`.

### Free-tier demo deploy (step by step)

1. **Database (Neon)**: create a free project and copy the pooled connection string; it becomes `DATABASE_URL` / `PROD_DATABASE_URL` (use the `postgresql+psycopg://` scheme).
2. **Backend image**: push to `main` so `deploy.yml` publishes `ghcr.io/<owner>/carvaluate-backend:latest` (model included), then make the GHCR package public (GitHub → Packages → package settings).
3. **Backend host (Render)**: New → Web Service → *Existing image* → `ghcr.io/<owner>/carvaluate-backend:latest`, port `8000`, health check path `/api/v1/ready`. Set `SECRET_KEY` (`openssl rand -hex 32`), `DATABASE_URL`, `ENV=production`, `CORS_ORIGINS=https://<your-app>.vercel.app`. Run migrations once with `PROD_DATABASE_URL` set as a repo secret (the deploy workflow applies them), or from a shell: `cd backend && DATABASE_URL=... uv run alembic upgrade head`.
4. **Frontend (Vercel)**: import the repo, root directory `frontend/`, env `VITE_API_URL=https://<your-service>.onrender.com`. Add `VERCEL_TOKEN` as a repo secret so later pushes deploy automatically.
5. **Verify**: `curl https://<your-service>.onrender.com/api/v1/ready` should report `model: ok` and `database: ok`; then add `DEPLOY_API_URL` as a repo secret to enable the post-deploy smoke test.
6. **Automatic backend rollouts**: Render → service → Settings → *Deploy Hook* → copy the URL into the `RENDER_DEPLOY_HOOK_URL` repo secret. Every push to `main` then redeploys the backend, and the smoke job waits until the live API serves the newly trained model before checking it.
7. **Rate limiting behind Render's proxy**: requests reach the app through Render's load balancer, so every visitor shares the proxy's address unless the proxy is trusted. The request log shows the direct `peer`; set `TRUSTED_PROXY_HOSTS` to the range it comes from (e.g. `10.0.0.0/8` if peers are `10.x.x.x`) so each visitor gets their own limit.

Free Render services sleep when idle, so the first request after a pause can take ~30–60 s. Two mitigations are built in: the SPA shows a "waking up the server" notice when a request runs long (and retries safe GET requests), and `.github/workflows/keep-warm.yml` pings `/health` every 10 minutes during Indian daytime. It pings `/health` rather than `/ready` so the Neon database can still suspend and use no free-tier compute.

### CI/CD

- PRs: lint, typecheck, tests (backend coverage gate, frontend, ML smoke train) — `.github/workflows/ci.yml`. The trained artifact is passed to the backend (pytest) and docker jobs; the docker job gates on `/api/v1/ready` plus an authenticated valuation, so a model-less image fails CI.
- main: migrate DB (when `PROD_DATABASE_URL` is set) → build+push model-carrying backend image → roll out on Render via `RENDER_DEPLOY_HOOK_URL` → wait until the live API serves the new model version → post-deploy smoke (`/ready` + one valuation) when `DEPLOY_API_URL` is set — `.github/workflows/deploy.yml`. The frontend deploys through Vercel's Git integration (or `VERCEL_TOKEN`).

**Deploy secrets** (repo → Settings → Secrets → Actions):

| Secret | Required | Purpose |
|---|---|---|
| `VERCEL_TOKEN` | for frontend deploys | Vercel CLI auth (`vercel pull/build/deploy`) |
| `PROD_DATABASE_URL` | for migrations | Target DB for `alembic upgrade head`; migrate job skips cleanly when unset |
| `DEPLOY_API_URL` | for deploy smoke | Public backend URL for the post-deploy readiness + valuation check and the keep-warm ping; both skip cleanly when unset |
| `RENDER_DEPLOY_HOOK_URL` | for backend rollouts | Render deploy hook; when set, each push to `main` redeploys the backend and the smoke waits for the new model version |

### Rollback runbook

1. **Backend**: redeploy previous image tag from GHCR (`docker run ghcr.io/<owner>/carvaluate-backend:<previous_sha>`); health check `GET /health`.
2. **Frontend**: `vercel rollback <deployment-url>` or promote previous deployment in the Vercel dashboard.
3. **Database**: migrations are additive; if a rollback is unavoidable, use the documented `alembic downgrade` path in the revision file. Never run destructive downgrades without a backup.

## ML model

- Dataset: synthetic-but-realistic used-car listings (see `ml/data/README.md` for provenance; verified metrics, reproduction steps, and limitations in `ml/README.md`).
- Model: XGBoost inside a scikit-learn `Pipeline` (identical preprocessing at train & inference), quantile q10/q90 models for the confidence band, permutation importance for attributions.
- Quality gate: training fails if holdout R² < 0.80 or MAPE > 12%.
- **Real-data benchmark**: because the training data is synthetic, `ml/benchmark_real.py` cross-validates the same approach on ~1,000 real Indian listings. XGBoost on a log target reaches **18% MAPE (11% median error) vs 34% for linear regression**, with R² 0.64 vs 0.58. Full table and analysis in `ml/README.md`; run with `make ml-benchmark`.
- Retrain: `make ml-train` (metrics land in `ml/metrics.json`, artifact in `ml/models/`).
