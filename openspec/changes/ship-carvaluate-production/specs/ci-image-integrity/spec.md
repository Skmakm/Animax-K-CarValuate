## ADDED Requirements

### Requirement: Model artifact present in CI-built images
The CI workflow SHALL ensure the container image built by the `docker` job contains the trained model artifact produced by the `ml` job in the same run, by passing `ml/models/` between jobs via actions artifact sharing with a single shared artifact name.

#### Scenario: Fresh checkout image includes artifact
- **WHEN** CI builds the runtime image from a fresh checkout after the `ml` job trained and uploaded `latest.joblib`
- **THEN** the image contains `/app/ml/models/latest.joblib` and the container's `/api/v1/ready` reports `model: ok`.

### Requirement: Readiness-based image smoke gate
The CI image smoke test SHALL gate on the readiness endpoint, not liveness: it MUST require `GET /api/v1/ready` to return HTTP 200 with `model: ok`, and MUST perform one authenticated valuation end-to-end.

#### Scenario: Model-less image fails CI
- **WHEN** the built image lacks the model artifact (e.g., artifact passing broken)
- **THEN** the smoke step fails because `/api/v1/ready` returns 503, and the CI job is red.

#### Scenario: Valuation smoke succeeds
- **WHEN** the smokes container is healthy
- **THEN** registering a throwaway user and calling `POST /api/v1/valuations` with a valid car returns HTTP 200 with a numeric estimated price.
