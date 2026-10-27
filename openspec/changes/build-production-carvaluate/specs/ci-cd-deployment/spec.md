## ADDED Requirements

### Requirement: CI pipeline on pull requests
GitHub Actions SHALL run on every PR: backend lint (ruff), typecheck (mypy), tests (pytest with coverage ≥ 80%), frontend lint/typecheck/test/build (eslint, tsc, vitest), and an ML smoke training run against sample data.

#### Scenario: PR gate
- **WHEN** a PR is opened
- **THEN** all CI jobs run and the PR cannot merge until they pass

#### Scenario: Coverage gate
- **WHEN** backend coverage drops below 80%
- **THEN** the CI test job fails

### Requirement: Backend container image
The project SHALL include a multi-stage Dockerfile producing a slim, non-root image that starts the API with uvicorn, and CI SHALL build and publish it to GHCR on merges to main.

#### Scenario: Image build
- **WHEN** CI builds the backend image
- **THEN** the build succeeds and the image runs `GET /health` successfully in CI

### Requirement: Frontend deployment to Vercel
The frontend SHALL be deployable to Vercel with SPA rewrites configured, `VITE_API_URL` env wiring, and CI-driven production deploys on main using a `VERCEL_TOKEN` secret.

#### Scenario: Production deploy
- **WHEN** a change merges to main and all checks pass
- **THEN** the frontend deploys to Vercel and the post-deploy URL returns 200

### Requirement: Database migrations in release path
Alembic migrations SHALL run against the target database before backend rollout, with an additive-migrations policy (no destructive changes without explicit downgrade).

#### Scenario: Migration applies on release
- **WHEN** the deploy pipeline runs
- **THEN** `alembic upgrade head` succeeds against the target DB before the new image receives traffic

### Requirement: Environment-based configuration
All runtime configuration SHALL come from environment variables documented in `.env.example`; the app SHALL fail fast at startup if required variables (e.g., `SECRET_KEY`, `DATABASE_URL`) are missing.

#### Scenario: Missing required env
- **WHEN** the backend starts without `SECRET_KEY`
- **THEN** startup fails with a clear message naming the variable
