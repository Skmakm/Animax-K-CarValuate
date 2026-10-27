## 1. Phase 0 — Baseline verification & first commit

- [x] 1.1 Run `make check` locally and fix nothing unless it reveals a real failure (record results; do not modify app code)
- [x] 1.2 Verify `git status --short` shows no secret/generated paths (`backend/.env`, `backend/.venv/`, `frontend/node_modules/`, `ml/models/latest.joblib`) staged for commit
- [x] 1.3 Set repo-local git identity if unset (`git config user.name`, `git config user.email`)
- [x] 1.4 Create the initial commit on `main` containing the full working tree minus gitignored paths
- [ ] 1.5 Add the GitHub remote (URL to be provided by user) and push `main`
- [ ] 1.6 Confirm the `CI` workflow runs green on the first push (`gh run watch` or Actions UI)

## 2. Phase 1 — CI image integrity (ci.yml)

- [x] 2.1 In `.github/workflows/ci.yml` `ml` job: after training, upload `ml/models/` via `actions/upload-artifact@v4` using a shared `MODEL_ARTIFACT_NAME` env
- [x] 2.2 In `ci.yml` `docker` job: download the artifact into `ml/models/` via `actions/download-artifact@v4` before the build step
- [x] 2.3 Replace the docker job's health smoke with a readiness gate: require `GET /api/v1/ready` = 200 with `model: ok` from the running container
- [x] 2.4 Extend the smoke to an end-to-end valuation: register a throwaway user via `/api/v1/auth/register`, then `POST /api/v1/valuations` expecting 200 with a numeric price
- [ ] 2.5 Open a PR with these changes; verify CI passes on the PR (the new gate validates itself) and merge

## 3. Phase 2 — Deploy pipeline (deploy.yml)

- [x] 3.1 In `.github/workflows/deploy.yml` `backend-image` job: train the model (same `uv run --project ../backend python train.py` entrypoint, quality-gated) and place `ml/models/latest.joblib` in the build context before `docker/build-push-action`
- [x] 3.2 Make `backend-image` depend on the `migrate` job (`needs: migrate`) so `alembic upgrade head` completes before the new image is pushed
- [x] 3.3 Add a post-deploy smoke job: `GET $DEPLOY_API_URL/api/v1/ready` = 200 plus one valuation call; skip explicitly when `DEPLOY_API_URL` is unset (mirror `HAS_DB` gating)
- [x] 3.4 Document the new deploy behavior and required secrets (`DEPLOY_API_URL` alongside `VERCEL_TOKEN`, `PROD_DATABASE_URL`) in `README.md` environment/deployment sections

## 4. Phase 2 — Production provisioning & first deploy

- [ ] 4.1 User provisions: GitHub repo exists (done in 1.5), managed Postgres (Neon/Supabase) with `PROD_DATABASE_URL` secret, `VERCEL_TOKEN` secret + Vercel project (root `frontend/`, `VITE_API_URL`), backend host with the GHCR image and `DEPLOY_API_URL` secret
- [ ] 4.2 Push/merge to `main`; watch the Deploy workflow complete (image with model, migrate, Vercel, smoke)
- [ ] 4.3 Verify production manually: readiness endpoint, register → valuation → history flow against the deployed URLs; set backend `CORS_ORIGINS` to the Vercel domain
- [ ] 4.4 Record rollback drill results per the README runbook (no destructive actions; read-only verification of previous image tag availability)
