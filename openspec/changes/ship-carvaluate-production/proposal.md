## Why

The CarValuate platform is fully built (FastAPI + XGBoost backend, React frontend, PostgreSQL, Docker, CI/CD workflows) but cannot ship: the repository has zero commits and no remote, and the deploy pipeline produces container images without the ML model artifact (`ml/models/*` is gitignored while `backend/Dockerfile` copies it from the build context). CI cannot catch this because its docker smoke test only checks the liveness endpoint, which never touches the model. The gap between "built" and "shippable" must be closed before this project can be demoed or deployed.

## What Changes

- **Version control baseline**: create the initial commit on `main` (all working source, no secrets), configure the GitHub remote, and confirm CI runs green on push.
- **CI image integrity**: the CI `ml` job's trained artifact is passed to the `docker` job via `actions/upload-artifact`/`download-artifact`; the image smoke gate switches from `/api/v1/health` (liveness) to `/api/v1/ready` (readiness: DB + model) plus an authenticated valuation call, so a model-less image fails CI.
- **Deployment pipeline fix**: `deploy.yml` downloads the trained artifact before building the production image; database migration is ordered before/with the image rollout; a post-deploy production smoke (readiness + valuation) verifies the release.
- No changes to application code, model, dataset, schemas, or frontend behavior; existing functionality is preserved as-is.

## Capabilities

### New Capabilities
- `version-control-baseline`: Source of truth lives on a committed `main` branch with a GitHub remote; secrets and generated artifacts stay untracked; CI executes on push.
- `ci-image-integrity`: CI-built container images provably contain the trained model artifact, enforced by a readiness-based smoke gate and inter-job artifact passing.
- `production-deployment`: Deploys to production are ordered (migrate before rollout), carry the model artifact, and are verified by a post-deploy smoke check.

### Modified Capabilities
<!-- None - openspec/specs/ is empty; the prior change's specs were never synced to main specs. -->

## Impact

- **Code**: `.github/workflows/ci.yml` and `.github/workflows/deploy.yml` only; plus git metadata (initial commit, remote).
- **Dependencies**: `actions/upload-artifact` / `actions/download-artifact` (v4) — new workflow dependencies; no Python/Node package changes.
- **Systems**: GitHub (repo, Actions secrets: `VERCEL_TOKEN`, `PROD_DATABASE_URL`), GHCR image, managed Postgres, Vercel. Requires the user to create the GitHub repo/remote and provision secrets.
- **Risks**: none to runtime behavior (workflows only); CI runtime grows slightly (artifact upload/download). The model artifact remains untracked (gitignored) by design — images get it via CI artifact passing, not via git.
