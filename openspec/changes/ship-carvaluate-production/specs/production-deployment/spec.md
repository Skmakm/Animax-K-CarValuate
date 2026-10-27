## ADDED Requirements

### Requirement: Production image carries the model artifact
The deploy workflow SHALL produce the trained model artifact in the build context (same training entrypoint and quality gate as CI) before building and pushing the production image, so the pushed GHCR image is ready to serve valuations.

#### Scenario: Pushed image is ready
- **WHEN** the deploy workflow builds and pushes the backend image to GHCR
- **THEN** a container started from that image with a valid `SECRET_KEY` and reachable `DATABASE_URL` reports `status: ok` on `GET /api/v1/ready` within its start period.

### Requirement: Ordered deploy with migration first
The deploy workflow SHALL run database migrations (`alembic upgrade head`) to completion before pushing the new production image, and SHALL skip migration cleanly (with an explicit log) when `PROD_DATABASE_URL` is not configured, matching the existing `HAS_DB` gating pattern.

#### Scenario: Migration precedes image push
- **WHEN** `PROD_DATABASE_URL` is configured and the deploy runs
- **THEN** the migrate job completes successfully before the backend-image job pushes the new tag.

#### Scenario: No database secret configured
- **WHEN** `PROD_DATABASE_URL` is absent
- **THEN** the migrate step is skipped without failing the workflow, and the image push proceeds.

### Requirement: Post-deploy production smoke
The deploy workflow SHALL verify the deployment after rollout: readiness check and one successful valuation against the deployed backend URL, with the check skipped explicitly when the backend URL is not configured.

#### Scenario: Deploy smoke passes
- **WHEN** the production backend URL is configured and the deploy completes
- **THEN** `GET <url>/api/v1/ready` returns 200 and a valuation call returns a numeric price; otherwise the workflow fails loudly.

#### Scenario: Smoke skipped when URL unconfigured
- **WHEN** no backend URL is configured
- **THEN** the smoke step is skipped with an explicit message and the workflow does not fail.
