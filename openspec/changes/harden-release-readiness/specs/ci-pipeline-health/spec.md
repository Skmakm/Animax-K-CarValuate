## ADDED Requirements

### Requirement: CI passes on main with a vulnerability-free lockfile
The backend CI job SHALL complete its dependency-audit step successfully, and the backend lockfile SHALL pin a `certifi` version that is not flagged by `pip-audit`.

#### Scenario: Dependency audit passes
- **WHEN** `uv run pip-audit --skip-editable` runs against the synced backend environment
- **THEN** it exits 0 with no known vulnerabilities reported.

#### Scenario: Audit gate still blocks on a vulnerable pin
- **WHEN** a dependency in the backend lockfile has a known vulnerability with a fix available
- **THEN** the backend CI job fails at the dependency-audit step.

### Requirement: Frontend CI job runs the whole gate
The frontend CI job SHALL run ESLint, Prettier, typecheck, Vitest, `npm audit`, and the production build to completion on the `main` branch, and SHALL NOT fail because of a test-runner incompatibility with the runner's Node version.

#### Scenario: Vitest starts its workers on CI
- **WHEN** the frontend CI job runs `npm run test -- --run`
- **THEN** all test files execute (no "Failed to start worker" errors) and the suite passes.

#### Scenario: Previously skipped steps execute
- **WHEN** the frontend CI job reaches the steps after Vitest
- **THEN** `npm audit (critical only)` and `Build` run and complete successfully rather than being skipped.

### Requirement: Docker smoke job executes
The docker CI job SHALL run after the backend and ML jobs pass and SHALL verify container readiness plus an authenticated valuation.

#### Scenario: Image gate runs on a green pipeline
- **WHEN** the backend and ML jobs succeed
- **THEN** the docker job builds the runtime image and passes the `/api/v1/ready` and valuation checks.

### Requirement: Deploy steps skip cleanly when a secret is missing
Each Deploy job that depends on an optional secret (`VERCEL_TOKEN`, `PROD_DATABASE_URL`, `DEPLOY_API_URL`) SHALL skip with an explicit log notice when that secret is unset, and SHALL run when it is set. The workflow SHALL NOT report a failure solely because an optional secret is absent.

#### Scenario: Vercel token absent
- **WHEN** the Deploy workflow runs on `main` and `VERCEL_TOKEN` is not configured
- **THEN** the frontend job prints a "skipping" notice and the Deploy workflow completes without a failure from that job.

#### Scenario: Vercel token present
- **WHEN** `VERCEL_TOKEN` is configured
- **THEN** the frontend job pulls, builds, and deploys to Vercel production.
