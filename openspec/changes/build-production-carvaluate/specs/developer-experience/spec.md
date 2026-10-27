## ADDED Requirements

### Requirement: One-command local environment
The repo SHALL provide `docker-compose up` that starts Postgres, runs migrations, seeds demo data, starts the backend, and serves the frontend with hot reload, plus documented non-Docker fallback commands in the README.

#### Scenario: Cold start
- **WHEN** a new clone runs `docker-compose up`
- **THEN** backend `/health` and frontend dev server both respond within two minutes

### Requirement: Seed and demo data
The repo SHALL include a seed script creating a demo user and sample quotes so the dashboard is non-empty on first run.

#### Scenario: Seeded demo account
- **WHEN** seeding runs
- **THEN** demo credentials from the README can log in and see sample quotes

### Requirement: Quality tooling wired end-to-end
The repo SHALL include ruff + mypy (backend), ESLint + Prettier + TypeScript strict (frontend), pre-commit hooks, and a Makefile/npm-scripts entrypoint running all checks locally.

#### Scenario: Local gate mirrors CI
- **WHEN** a developer runs the single `make check` target
- **THEN** the same lint/typecheck/test suites as CI execute

### Requirement: Project documentation
The README SHALL cover quickstart, architecture overview, API docs links, environment variables, deployment steps, and rollback runbook.

#### Scenario: New contributor onboarding
- **WHEN** a contributor follows the README quickstart
- **THEN** they reach a working local environment without consulting other sources
